// mono.cc -- the whole S2ST pipeline in ONE process (skeleton).
//
//   capture (wall-clock replay) -> VAD -> ASR  [Adreno/OpenCL, own thread]
//                                      -> MT   [Hexagon/HTP, own thread, streaming]
//                                      -> TTS  [CPU/ORT, own thread, per clause]
//
// What the two-server harness could not do, and this does:
//   * ASR of utterance N+1 overlaps MT/TTS of utterance N (measured: -1.3 s per
//     pair, measured with a one-process co-residency probe), with each stage on its own thread and device.
//   * Speculative ASR: decode starts after --spec-ms of silence, inside the VAD
//     hangover; if speech resumes the result is discarded (WORKLOG §17, config E:
//     same transcripts, 19 -> 11 of 113 utterances over 2 s).
//   * Per-language policy (WORKLOG §17, config G): for en/vi/ko, segments are cut
//     at real pauses (>= --pause-ms, >= --min-seg s of speech) and decoded while
//     the user is still talking; zh uses the speculative one-shot only.
//   * ASR decoder on the NPU with a NaN guard (--asr-dev HTP0 --asr-fallback):
//     non-finite logits abort the decode and the segment is re-run on a GPU copy.
//   * Explicit MT prompt-KV swapping: the KV state of each target language's
//     system prompt is saved once (llama_state_seq_get_data) and restored when
//     the direction changes, so language pair/direction can change per utterance.
//
// Input is a script of "wav src tgt" lines, replayed back to back on a wall clock
// with --gap-ms of silence between them. Output: per-utterance JSONL timings
// (all relative to the last speech sample) and the synthesised speech as a WAV
// laid out on the same timeline.
//
// --live: the same pipeline on the phone's microphone (AAudio, 16 kHz) and speaker
// (AAudio, 22.05 kHz). Half duplex by default: the mic is ignored while the
// translation plays and for --mute-tail-ms after, so the phone does not translate
// itself. Direction is set with --pair SRC,TGT and changed at run time by lines on
// stdin (or --control FILE): "s" swaps, "vi en" sets source and target, "q" quits.
//
// --esp DEV: the ESP32 mode switch on its USB serial port (raw, one byte per message), read from
// process start, so it is served while the models load too.
//   ESP -> phone
//   '1'..'N' -> language pair N of --esp-modes (default en-vi,zh-vi,ko-vi), auto direction.
//               Answered with the digit once in effect (the ESP's LED: blinking -> solid). Switching
//               is instant (all voices and MT targets load at start); during the load the latest
//               press wins and is answered when LISTENING.
//   '0'      -> rest: exit 0 -- at once, aborting the load, if still loading. The supervisor
//               (translator_boot.sh) answers '0' once the process is gone and the models unloaded.
//   'W'      -> watchdog: answered 'W' straight away, loading or not, then the live mode digit once
//               ready (so an ESP that reset learns the state).
//   '+' '-'  -> volume one step up / down (button 3 / 1 held; repeats while held), once loaded. Level
//               0..15 (15 = full scale, 2.5 dB per step), a short ping at the new level, saved in
//               --volume-file (default volume.txt, read at start). Not answered.
//   phone -> ESP, unasked: 'H' at a THERMAL STOP (the supervisor restarts it once cool).
// --esp-mode N: the mode it was started for, answered as soon as LISTENING is printed.
#include <aaudio/AAudio.h>

#include <cctype>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <termios.h>
#include <unistd.h>

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include "http.h"
#include "pipeline.h"
#include "tts.h"
#include "vad.h"
#include "silero.h"

using namespace s2st;
using clk = std::chrono::steady_clock;

static clk::time_point g_t0;
static double now_ms() { return std::chrono::duration<double, std::milli>(clk::now() - g_t0).count(); }

// All contexts on HTP0 share one ggml-hexagon session (op batch, request/response
// sequence, dspqueue) and it has no lock. ASR and MT run on two threads, so every
// call that can submit to or wait on the NPU (decode, logits/sampling, KV state,
// memory ops) holds this lock, and ends with llama_synchronize so no request is
// left in flight for the other thread to read. Without it: fusion segfaults,
// "rsp.seq" asserts and dspqueue_read failures (2026-11-07, 7 crashes in ~420 utterances).
static std::mutex g_npu_mutex;      // the Hexagon session MT runs on (and ASR, when they share one)
static std::mutex g_asr_npu_mutex;  // ASR's own session (--asr-dev HTP1): no lock in common with MT
static bool g_npu_shared = true;    // ASR and MT on the same Hexagon device -> one session -> one lock
static std::unique_lock<std::mutex> npu_lock(bool on_npu) {   // ASR's lock
    if (!on_npu) return std::unique_lock<std::mutex>();
    return std::unique_lock<std::mutex>(g_npu_shared ? g_npu_mutex : g_asr_npu_mutex);
}
// ASR before MT on the NPU. Both lock per decode step and std::mutex is not fair, so the ASR of a new
// utterance crawled while MT of the previous one ran (the p90 of "ASR after end of speech" was 1.5 s).
// Playback is held while the user speaks anyway, so MT waiting costs nothing the user hears first.
static std::atomic<int> g_asr_running{0};
struct AsrRunning { AsrRunning() { ++g_asr_running; } ~AsrRunning() { --g_asr_running; } };
static std::unique_lock<std::mutex> npu_lock_mt() {
    while (g_npu_shared && g_asr_running.load() > 0) std::this_thread::sleep_for(std::chrono::microseconds(500));
    return std::unique_lock<std::mutex>(g_npu_mutex);
}

// ── small thread-safe queue ──────────────────────────────────────────────────
template <class T> class Queue {
public:
    void push(T v) { { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(v)); } cv_.notify_all(); }
    bool pop(T * out) {   // false once closed and drained
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return false;
        *out = std::move(q_.front()); q_.pop_front();
        return true;
    }
    void close() { { std::lock_guard<std::mutex> l(m_); closed_ = true; } cv_.notify_all(); }
private:
    std::mutex m_; std::condition_variable cv_; std::deque<T> q_; bool closed_ = false;
};

static bool read_wav16k(const std::string & path, std::vector<float> * out) {
    std::ifstream f(path, std::ios::binary);
    std::string a((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (a.size() < 44 || a.compare(0, 4, "RIFF")) return false;
    for (size_t p = 12; p + 8 <= a.size();) {
        uint32_t sz; std::memcpy(&sz, &a[p + 4], 4);
        if (a.compare(p, 4, "data") == 0) {
            size_t n = std::min<size_t>(sz, a.size() - p - 8) / 2;
            out->resize(n);
            for (size_t i = 0; i < n; ++i) { int16_t s; std::memcpy(&s, &a[p + 8 + 2 * i], 2); (*out)[i] = s / 32768.f; }
            return true;
        }
        p += 8 + sz + (sz & 1);
    }
    return false;
}

// ── live audio (AAudio) ──────────────────────────────────────────────────────
static aaudio_input_preset_t input_preset(const std::string & n) {
    if (n == "voice_communication") return AAUDIO_INPUT_PRESET_VOICE_COMMUNICATION;   // Android AEC + noise suppression
    if (n == "camcorder")           return AAUDIO_INPUT_PRESET_CAMCORDER;
    if (n == "generic")             return AAUDIO_INPUT_PRESET_GENERIC;
    if (n == "voice_recognition")   return AAUDIO_INPUT_PRESET_VOICE_RECOGNITION;   // did not pick up speech live (2026-11-07)
    std::fprintf(stderr, "unknown --preset %s, using voice_communication\n", n.c_str());
    return AAUDIO_INPUT_PRESET_VOICE_COMMUNICATION;  // "unprocessed" returns all zeros on this phone (README, The room)
}

class Mic {
public:
    bool open(const std::string & preset) {
        AAudioStreamBuilder * b = nullptr;
        if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) return false;
        AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_INPUT);
        AAudioStreamBuilder_setSampleRate(b, 16000);
        AAudioStreamBuilder_setChannelCount(b, 1);
        AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
        AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        AAudioStreamBuilder_setInputPreset(b, input_preset(preset));
        AAudioStreamBuilder_setBufferCapacityInFrames(b, 16000);   // 1 s of slack if the loop stalls
        aaudio_result_t r = AAudioStreamBuilder_openStream(b, &s_);
        AAudioStreamBuilder_delete(b);
        if (r != AAUDIO_OK) { std::fprintf(stderr, "mic: %s\n", AAudio_convertResultToText(r)); s_ = nullptr; return false; }
        if (AAudioStream_getSampleRate(s_) != 16000) { std::fprintf(stderr, "mic: got %d Hz, need 16000\n", AAudioStream_getSampleRate(s_)); return false; }
        return AAudioStream_requestStart(s_) == AAUDIO_OK;
    }
    // exactly n samples, blocking; false on a stream error
    bool read(std::vector<float> * out, std::vector<int16_t> * raw, size_t n) {
        raw->resize(n);
        size_t got = 0;
        while (got < n) {
            aaudio_result_t r = AAudioStream_read(s_, raw->data() + got, n - got, 1000000000LL);
            if (r < 0) { std::fprintf(stderr, "mic read: %s\n", AAudio_convertResultToText(r)); return false; }
            got += (size_t)r;
        }
        out->resize(n);
        for (size_t i = 0; i < n; ++i) (*out)[i] = (*raw)[i] / 32768.f;
        return true;
    }
    int xruns() const { return s_ ? AAudioStream_getXRunCount(s_) : 0; }
    ~Mic() { if (s_) { AAudioStream_requestStop(s_); AAudioStream_close(s_); } }
private:
    AAudioStream * s_ = nullptr;
};

// Output volume, set from the ESP (--esp: '+' / '-'). Level 0..15 like Android's media steps; 15 = full
// scale (the loudness before volume control existed), 2.5 dB per step, 0 = silent. Saved in
// --volume-file so it survives restarts.
constexpr int VOL_MAX = 15;
static std::atomic<int> g_volume{VOL_MAX};
static float vol_gain(int level) { return level <= 0 ? 0.f : std::pow(10.f, (level - VOL_MAX) * 2.5f / 20.f); }

// Plays queued clips back to back on its own thread, in 20 ms chunks: the volume applies at once,
// even mid-sentence, and a ping (volume feedback) is mixed in straight away rather than queued.
class Speaker;
static std::mutex g_speaker_m;
static Speaker * g_speaker = nullptr;   // the open speaker, for the ESP thread (null before open / after close)
class Speaker {
public:
    bool open() {
        AAudioStreamBuilder * b = nullptr;
        if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) return false;
        AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_OUTPUT);
        AAudioStreamBuilder_setSampleRate(b, 22050);   // Piper medium voices
        AAudioStreamBuilder_setChannelCount(b, 1);
        AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
        AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        AAudioStreamBuilder_setUsage(b, AAUDIO_USAGE_MEDIA);
        aaudio_result_t r = AAudioStreamBuilder_openStream(b, &s_);
        AAudioStreamBuilder_delete(b);
        if (r != AAUDIO_OK) { std::fprintf(stderr, "speaker: %s\n", AAudio_convertResultToText(r)); s_ = nullptr; return false; }
        if (AAudioStream_requestStart(s_) != AAUDIO_OK) return false;
        th_ = std::thread([this] { loop(); });
        { std::lock_guard<std::mutex> l(g_speaker_m); g_speaker = this; }
        return true;
    }
    // short ping at this gain, like a phone's volume keys; a ping still playing restarts
    void ping(float gain) {
        std::vector<float> p(RATE * 70 / 1000);                        // 70 ms, 1.1 kHz, 4 ms attack, fast decay
        for (size_t i = 0; i < p.size(); ++i) {
            const float t = (float)i / RATE;
            p[i] = 0.45f * gain * std::min(1.f, t / 0.004f) * std::exp(-t / 0.018f) * std::sin(2.f * 3.14159265f * 1100.f * t);
        }
        { std::lock_guard<std::mutex> l(m_); ping_ = std::move(p); ping_at_ = 0; }
        cv_.notify_all();
    }
    void play(std::vector<float> pcm) { { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(pcm)); } cv_.notify_all(); }
    // while held, no new clip starts (one already playing finishes)
    void hold(bool h) {
        if (hold_.exchange(h) && !h) { { std::lock_guard<std::mutex> l(m_); } cv_.notify_all(); }   // lock: no lost wakeup
    }
    // about to play, being written, or still in the device buffer. A clip held back
    // does not count: muting the mic then would stop the VAD from ever seeing the
    // user stop, and the hold would never end.
    bool busy() {
        { std::lock_guard<std::mutex> l(m_); if (writing_ || (!q_.empty() && !hold_)) return true; }
        return s_ && AAudioStream_getFramesWritten(s_) > AAudioStream_getFramesRead(s_);
    }
    ~Speaker() {
        { std::lock_guard<std::mutex> l(g_speaker_m); if (g_speaker == this) g_speaker = nullptr; }
        { std::lock_guard<std::mutex> l(m_); stop_ = true; } cv_.notify_all();
        if (th_.joinable()) th_.join();
        if (s_) { AAudioStream_requestStop(s_); AAudioStream_close(s_); }
    }
private:
    static constexpr int RATE = 22050;
    static constexpr size_t CHUNK = RATE / 50;                        // 20 ms
    void loop() {
        std::vector<float> mix;
        std::vector<int16_t> buf;
        for (;;) {
            std::vector<float> pcm;
            bool clip = false;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return (!q_.empty() && !hold_) || ping_at_ < ping_.size() || stop_; });
                if (stop_) return;
                if (!q_.empty() && !hold_) { pcm = std::move(q_.front()); q_.pop_front(); clip = true; }
                writing_ = true;
            }
            for (size_t at = 0;;) {                                   // the clip (if any) and any ping, chunk by chunk
                const size_t n = clip ? std::min(CHUNK, pcm.size() - at) : 0;
                const float g = vol_gain(g_volume);
                {
                    std::lock_guard<std::mutex> l(m_);
                    const size_t p = std::min(CHUNK, ping_.size() - ping_at_);
                    mix.assign(std::max(n, p), 0.f);
                    for (size_t i = 0; i < n; ++i) mix[i] = pcm[at + i] * g;
                    for (size_t i = 0; i < p; ++i) mix[i] += ping_[ping_at_ + i];
                    ping_at_ += p;
                }
                if (mix.empty()) break;
                buf.resize(mix.size());
                for (size_t i = 0; i < mix.size(); ++i) buf[i] = (int16_t)(std::max(-1.f, std::min(1.f, mix[i])) * 32767);
                for (size_t w = 0; w < buf.size();) {
                    aaudio_result_t r = AAudioStream_write(s_, buf.data() + w, buf.size() - w, 1000000000LL);
                    if (r < 0) { std::fprintf(stderr, "speaker write: %s\n", AAudio_convertResultToText(r)); break; }
                    w += (size_t)r;
                }
                at += n;
            }
            std::lock_guard<std::mutex> l(m_); writing_ = false;
        }
    }
    AAudioStream * s_ = nullptr;
    std::thread th_;
    std::mutex m_; std::condition_variable cv_;
    std::deque<std::vector<float>> q_;
    std::vector<float> ping_; size_t ping_at_ = 0;                    // ping samples (already scaled) and position
    bool writing_ = false, stop_ = false;
    std::atomic<bool> hold_{false};
};

// Streams 16-bit mono PCM to a WAV file; the header sizes are patched on close.
class WavWriter {
public:
    bool open(const std::string & path, int rate) {
        f_.open(path, std::ios::binary);
        if (!f_) return false;
        const uint32_t z = 0, fmt = 16, r = rate, br = rate * 2; const uint16_t pcm = 1, ch = 1, ba = 2, bits = 16;
        f_.write("RIFF", 4); f_.write((const char *)&z, 4); f_.write("WAVEfmt ", 8); f_.write((const char *)&fmt, 4);
        f_.write((const char *)&pcm, 2); f_.write((const char *)&ch, 2); f_.write((const char *)&r, 4);
        f_.write((const char *)&br, 4); f_.write((const char *)&ba, 2); f_.write((const char *)&bits, 2);
        f_.write("data", 4); f_.write((const char *)&z, 4);
        return true;
    }
    void write(const std::vector<int16_t> & s) { if (f_) { f_.write((const char *)s.data(), s.size() * 2); n_ += s.size() * 2; } }
    ~WavWriter() {
        if (!f_) return;
        const uint32_t riff = 36 + n_, data = n_;
        f_.seekp(4); f_.write((const char *)&riff, 4); f_.seekp(40); f_.write((const char *)&data, 4);
    }
private:
    std::ofstream f_; uint32_t n_ = 0;
};

// Direction for the next utterance, changed by the control thread. The control
// thread is detached (it may sit in a blocking read), so its state is global.
static std::mutex g_dir_m;
static std::string g_src = "en", g_tgt = "vi";
static std::atomic<bool> g_quit{false};
static void on_signal(int) { g_quit = true; }
static void get_dir(std::string * s, std::string * t) { std::lock_guard<std::mutex> l(g_dir_m); *s = g_src; *t = g_tgt; }

static void control_loop(FILE * f) {
    char line[256];
    while (!g_quit && f && std::fgets(line, sizeof line, f)) {
        for (char * p = line; *p; ++p) if ((unsigned char)*p < 0x20) *p = ' ';   // stray control bytes from the terminal
        std::istringstream is(line);
        std::vector<std::string> w; std::string x;
        while (is >> x) w.push_back(x);
        if (w.empty()) continue;
        if (w[0] == "pair" && w.size() == 3) w.erase(w.begin());
        if (w[0] == "q" || w[0] == "quit") { g_quit = true; break; }
        std::lock_guard<std::mutex> l(g_dir_m);
        if (w[0] == "s" || w[0] == "swap") std::swap(g_src, g_tgt);
        else if (w.size() == 2 && w[0] != w[1] && lang_names().count(w[0]) && lang_names().count(w[1])) { g_src = w[0]; g_tgt = w[1]; }
        else if (w[0] != "?") { std::printf("?? commands: s (swap) | SRC TGT (en vi zh ko) | ? | q\n"); std::fflush(stdout); continue; }
        std::printf(">> now %s -> %s\n", g_src.c_str(), g_tgt.c_str()); std::fflush(stdout);
    }
}

// ESP32 mode switch (--esp): see the header comment.
static int g_esp_fd = -1;
static std::string g_volume_file = "volume.txt"; // --volume-file: the level, one number; "" = not saved
static std::vector<std::pair<std::string, std::string>> g_esp_modes;   // mode N = g_esp_modes[N - 1]
static std::atomic<int> g_esp_mode{0};
static std::atomic<bool> g_esp_ready{false};   // LISTENING: mode digits are answered from now on
static std::mutex g_esp_m;                       // orders "set mode + answer" against the ready answer

static bool esp_open(const std::string & path) {
    g_esp_fd = open(path.c_str(), O_RDWR | O_NOCTTY);
    if (g_esp_fd < 0) return false;
    termios t{};
    if (tcgetattr(g_esp_fd, &t) == 0) {      // a tty: raw bytes, a read returns as soon as one arrives
        cfmakeraw(&t);
        t.c_cc[VMIN] = 1; t.c_cc[VTIME] = 0;
        tcsetattr(g_esp_fd, TCSANOW, &t);    // no flush: presses made since the supervisor started us count
    }
    return true;
}
static void esp_send_char(char c) { if (g_esp_fd >= 0 && write(g_esp_fd, &c, 1) != 1) std::fprintf(stderr, "esp: write failed\n"); }
static void esp_send(int mode) { esp_send_char((char)('0' + mode)); }
static bool esp_set_mode(int mode) {
    if (mode < 1 || mode > (int)g_esp_modes.size()) return false;
    std::lock_guard<std::mutex> l(g_dir_m);
    g_src = g_esp_modes[mode - 1].first; g_tgt = g_esp_modes[mode - 1].second;
    g_esp_mode = mode;
    return true;
}
static void esp_ready() {                        // main thread, at LISTENING: the mode is live
    std::lock_guard<std::mutex> l(g_esp_m);
    g_esp_ready = true;
    if (g_esp_mode > 0) esp_send(g_esp_mode);   // the start mode, or the latest press during the load
}
static void esp_loop() {
    char c;
    while (!g_quit) {
        const ssize_t n = read(g_esp_fd, &c, 1);
        if (n <= 0) { std::printf(">> ESP link closed (%s); still translating\n", n < 0 ? std::strerror(errno) : "EOF"); std::fflush(stdout); return; }
        if (c == 'W') {                          // watchdog: answer, then our state (an ESP that reset resyncs)
            esp_send_char('W');
            std::lock_guard<std::mutex> l(g_esp_m);
            if (g_esp_ready && g_esp_mode > 0) esp_send(g_esp_mode);
            continue;
        }
        if (c == '+' || c == '-') {              // volume step (a held button repeats it); ping at the new level
            if (!g_esp_ready) continue;          // nothing plays while loading
            const int v = std::max(0, std::min(VOL_MAX, g_volume.load() + (c == '+' ? 1 : -1)));
            g_volume = v;
            if (!g_volume_file.empty()) { std::ofstream f(g_volume_file); f << v << "\n"; }
            { std::lock_guard<std::mutex> l(g_speaker_m); if (g_speaker) g_speaker->ping(vol_gain(v)); }
            std::printf(">> ESP: volume %d/%d\n", v, VOL_MAX); std::fflush(stdout);
            continue;
        }
        if (c == '0') {
            std::printf(">> ESP: mode 0, resting (unloading models)\n"); std::fflush(stdout);
            if (!g_esp_ready) std::_Exit(0);     // still loading: stop now, the OS frees everything
            g_quit = true;
            return;
        }
        const int mode = c - '0';
        if (mode < 1 || mode > 9) continue;
        std::lock_guard<std::mutex> l(g_esp_m);
        if (esp_set_mode(mode)) {
            std::printf(">> ESP: mode %d, %s <-> %s%s\n", mode, g_src.c_str(), g_tgt.c_str(), g_esp_ready ? "" : " (after loading)");
            std::fflush(stdout);
            if (g_esp_ready) esp_send(mode);     // a repeat is answered too: the ESP may have missed it
        }
    }
}

static ggml_backend_dev_t dev(const char * name) {
    ggml_backend_dev_t d = ggml_backend_dev_by_name(name);
    if (!d) { std::fprintf(stderr, "no device %s\n", name); std::exit(1); }
    return d;
}

// ── ASR: Qwen3-ASR on the Adreno ─────────────────────────────────────────────
// Where one ASR run spends its time (ms), for the 2 s budget: audio encoder (GPU), prefill of prompt +
// audio tokens (NPU), language pick, text decode (NPU) with its token count.
struct AsrTiming { double enc = 0, prefill = 0, pick = 0, decode = 0; int n_audio = 0, n_text = 0; };

struct AsrJob {
    int uid = 0; std::string src; std::vector<float> audio;
    std::atomic<bool> stale{false}, done{false};
    std::string text; double t_start = -1, t_done = -1;
    bool nan = false, fallback = false;    // NaN guard fired / re-run on the fallback engine
    bool empty = false;                    // nothing to decode (no speech after the last cut)
    std::string lang;                      // src "" (auto): language the ASR detected (code, or "" if not one we know)
    std::vector<std::string> cands;        // src "": the languages it may pick from (empty = any, free decode)
    double lid_margin = 0;                 // logit lead of the picked language over the runner-up
    AsrTiming timing;
};

class AsrEngine {
public:
    // dec_dev: where the text decoder runs; enc_dev: the audio encoder (mmproj).
    // The encoder is broken on HTP0 (WORKLOG §18), so keep it on GPUOpenCL.
    // share_enc: reuse another engine's audio encoder instead of loading a second copy (~339 MB weights
    // + ~554 MB compute buffer on the GPU). Only valid for the SAME gguf (mtmd keeps the text model for
    // its vocab and embedding width) and when the two engines never run at the same time: the encoder
    // output buffer belongs to the context. The owner must outlive this engine.
    bool load(const char * gguf, const char * mmproj, int n_threads,
              const char * dec_dev = "GPUOpenCL", const char * enc_dev = "GPUOpenCL",
              const AsrEngine * share_enc = nullptr) {
        ggml_backend_dev_t ds[] = {dev(dec_dev), nullptr};
        npu_ = std::strcmp(dec_dev, "HTP0") == 0;
        auto mp = llama_model_default_params(); mp.devices = ds; mp.n_gpu_layers = 99;
        model_ = llama_model_load_from_file(gguf, mp);
        if (!model_) return false;
        auto cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_batch = 2048;
        cp.n_threads = cp.n_threads_batch = n_threads;
        ctx_ = llama_init_from_model(model_, cp);
        voc_ = llama_model_get_vocab(model_);
        if (share_enc) { mt_ = share_enc->mt_; own_mt_ = false; return ctx_ && mt_; }
        auto xp = mtmd_context_params_default();
        xp.use_gpu = true; xp.device = dev(enc_dev); xp.print_timings = false; xp.n_threads = n_threads;
        mt_ = mtmd_init_from_file(mmproj, model_, xp);
        return ctx_ && mt_;
    }
    // Same prompt as the GGUF evals, with the known source language prefilled
    // (saves ~4 decode steps; WORKLOG §17). src "" leaves the language to the model:
    //  - cands given: the prompt stops at "language", the candidate whose name's first
    //    token scores highest is prefilled, decoding continues from there. Free choice
    //    called short English phrases from the phone mic Korean ("Hello" -> "안녕").
    //  - no cands: the model writes "language Vietnamese<asr_text>..." itself.
    // *lang gets the language's code ("" when it names one outside lang_names(), e.g. "None").
    // *nan is set when the logits go non-finite -- the NPU failure mode seen under
    // thermal stress: either the whole prefill row, or later decode steps only.
    std::string run(const std::vector<float> & pcm, const std::string & src, bool * nan = nullptr, std::string * lang = nullptr,
                    const std::vector<std::string> & cands = {}, double * margin = nullptr, AsrTiming * tm = nullptr) {
        AsrTiming tmp; AsrTiming & T = tm ? *tm : tmp; T = AsrTiming{};
        if (nan) *nan = false;
        if (lang) lang->clear();
        std::unique_ptr<AsrRunning> first;     // NPU decoder: MT waits while this runs
        if (npu_) first = std::make_unique<AsrRunning>();
        const bool pick = src.empty() && !cands.empty();
        { auto l = npu_lock(npu_); llama_memory_clear(llama_get_memory(ctx_), true); }
        // --asr-context: a system turn before the audio, as in training (empty there) and Qwen3-ASR's
        // context/hotword biasing; without it the prompt is the one the GGUF evals used (no system turn)
        std::string p = (ctx_set_ ? "<|im_start|>system\n" + context_ + "<|im_end|>\n" : std::string()) +
                        std::string("<|im_start|>user\n") + mtmd_default_marker() +
                        "<|im_end|>\n<|im_start|>assistant\n" + (pick ? std::string("language") : src.empty() ? std::string() : "language " + lang_names().at(src) + "<asr_text>");
        mtmd_bitmap * bm = mtmd_bitmap_init_from_audio(pcm.size(), pcm.data());
        mtmd_input_text txt{p.c_str(), p.size(), false, true};
        mtmd_input_chunks * ch = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[] = {bm};
        std::string out;
        // mtmd_helper_eval_chunks, unrolled: the audio encoder (GPU) runs outside the NPU lock
        bool ok = mtmd_tokenize(mt_, ch, &txt, bms, 1) == 0;
        llama_pos n_past = 0;
        const size_t n_ch = ok ? mtmd_input_chunks_size(ch) : 0;
        for (size_t i = 0; ok && i < n_ch; ++i) {
            const mtmd_input_chunk * c = mtmd_input_chunks_get(ch, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                auto l = npu_lock(npu_);
                const double t0 = now_ms();
                ok = mtmd_helper_eval_chunk_single(mt_, ctx_, c, n_past, 0, llama_n_batch(ctx_), i + 1 == n_ch, &n_past) == 0;
                llama_synchronize(ctx_);
                T.prefill += now_ms() - t0;
            } else {
                double t0 = now_ms();
                ok = mtmd_encode_chunk(mt_, c) == 0;
                T.enc += now_ms() - t0;
                T.n_audio += (int)mtmd_input_chunk_get_n_tokens(c);
                if (!ok) break;
                auto l = npu_lock(npu_);
                t0 = now_ms();
                ok = mtmd_helper_decode_image_chunk(mt_, ctx_, c, mtmd_get_output_embd(mt_), n_past, 0, llama_n_batch(ctx_), &n_past, nullptr, nullptr) == 0;
                llama_synchronize(ctx_);
                T.prefill += now_ms() - t0;
            }
        }
        if (ok) {
            llama_sampler * s = llama_sampler_init_greedy();
            const int n_vocab = llama_vocab_n_tokens(voc_);
            bool bad = false;
            {   // full check of the first row: about 0.1 ms
                auto l = npu_lock(npu_);
                const float * lg = llama_get_logits_ith(ctx_, -1);
                for (int v = 0; v < n_vocab && !bad; ++v) bad = !std::isfinite(lg[v]);
            }
            const double t_pick = now_ms();
            if (pick && !bad) {
                std::string best; float b1 = -INFINITY, b2 = -INFINITY;
                {
                    auto l = npu_lock(npu_);
                    const float * lg = llama_get_logits_ith(ctx_, -1);
                    for (auto & c : cands) {
                        const std::vector<llama_token> t = tokenize(" " + lang_names().at(c), false);
                        const float v = t.empty() ? -INFINITY : lg[t[0]];
                        if (v > b1) { b2 = b1; b1 = v; best = c; } else if (v > b2) b2 = v;
                    }
                }
                if (lang) *lang = best;
                if (margin) *margin = std::isfinite(b2) ? b1 - b2 : 0;
                std::vector<llama_token> t = tokenize(" " + lang_names().at(best) + "<asr_text>", true);
                auto l = npu_lock(npu_);
                bad = llama_decode(ctx_, llama_batch_get_one(t.data(), (int)t.size())) != 0;
                llama_synchronize(ctx_);
            }
            T.pick = now_ms() - t_pick;
            const double t_dec = now_ms();
            for (int i = 0; i < 256 && !bad; ++i) {
                auto l = npu_lock(npu_);
                const float * lg = llama_get_logits_ith(ctx_, -1);
                llama_token t = llama_sampler_sample(s, ctx_, -1);
                if (!std::isfinite(lg[t]) || !std::isfinite(lg[0])) { bad = true; break; }
                if (llama_vocab_is_eog(voc_, t)) break;
                char buf[256]; int n = llama_token_to_piece(voc_, t, buf, sizeof buf, 0, true);
                if (n > 0) out.append(buf, n);
                ++T.n_text;
                if (llama_decode(ctx_, llama_batch_get_one(&t, 1))) break;
                llama_synchronize(ctx_);
            }
            T.decode = now_ms() - t_dec;   // includes waits for the lock (none with separate sessions)
            llama_sampler_free(s);
            if (bad) { if (nan) *nan = true; out.clear(); }
        }
        mtmd_input_chunks_free(ch);
        mtmd_bitmap_free(bm);
        if (lang && src.empty() && !pick && out.compare(0, 9, "language ") == 0) {
            const std::string name = out.substr(9, out.find("<asr_text>") - std::min(out.size(), (size_t)9));
            for (auto & l : lang_names()) if (l.second == name) *lang = l.first;
        }
        return clean_asr_text(out);
    }
    std::vector<llama_token> tokenize(const std::string & s, bool special) const {
        std::vector<llama_token> t(s.size() + 8);
        const int n = llama_tokenize(voc_, s.c_str(), (int)s.size(), t.data(), (int)t.size(), false, special);
        t.resize(n > 0 ? n : 0);
        return t;
    }
    void set_context(const std::string & c) { context_ = c; ctx_set_ = true; }
    ~AsrEngine() { if (mt_ && own_mt_) mtmd_free(mt_); if (ctx_) llama_free(ctx_); if (model_) llama_model_free(model_); }
    bool loaded() const { return ctx_ && mt_; }
private:
    bool own_mt_ = true;
    std::string context_; bool ctx_set_ = false;
    llama_model * model_ = nullptr; llama_context * ctx_ = nullptr; mtmd_context * mt_ = nullptr;
    const llama_vocab * voc_ = nullptr;
    bool npu_ = false;
};

// ── MT: Hy-MT2 on the Hexagon NPU, with per-target prompt-KV swapping ────────
class MtEngine {
public:
    bool load(const char * gguf, int n_threads, const char * device = "HTP0") {
        ggml_backend_dev_t ds[] = {dev(device), nullptr};
        auto mp = llama_model_default_params(); mp.devices = ds; mp.n_gpu_layers = 99;
        model_ = llama_model_load_from_file(gguf, mp);
        if (!model_) return false;
        auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 512;
        cp.n_threads = cp.n_threads_batch = n_threads;
        ctx_ = llama_init_from_model(model_, cp);
        voc_ = llama_model_get_vocab(model_);
        return ctx_ != nullptr;
    }

    // Everything before the source text is fixed per target language. Render the
    // chat template around a placeholder and split there, so the prefix can be
    // prefilled once and its KV state reused.
    void split_prompt(const std::string & tgt, std::string * pre, std::string * post) {
        // Hy-MT2's chat template, written out. Do NOT use llama_chat_apply_template
        // here: its heuristic sees <｜hy_begin▁of▁sentence｜> + <｜hy_Assistant｜> and
        // picks the Hunyuan-VL renderer, which emits "<bos>{content}<｜hy_User｜>" with
        // no assistant turn -- the model then writes the next *user* message ("I can't
        // get the game to start up") instead of a translation. This string matches
        // llama-server's Jinja rendering of the GGUF template byte for byte.
        static const std::string PH = "\x01SRC\x01";
        const std::string user = official_prompt ? mt_prompt_official(PH, tgt) : mt_prompt(PH, tgt, {});
        const std::string all = "<｜hy_begin▁of▁sentence｜><｜hy_User｜>" + user + "<｜hy_Assistant｜>";
        const size_t k = all.find(PH);
        const int n = (int)all.size();
        *pre = all.substr(0, k);
        *post = all.substr(k + PH.size());
        if (std::getenv("MONO_DUMP_PROMPT"))
            std::fprintf(stderr, "[mt prompt %s] n=%d pre=<<%s>> post=<<%s>>\n", tgt.c_str(), n, pre->c_str(), post->c_str());
    }

    // Make the KV cache hold exactly tgt's prompt prefix. Returns ms spent and
    // how it got there: "keep" (same target, trim the old suffix), "restore"
    // (saved state copied back), or "prefill" (first use of this target).
    double prepare(const std::string & tgt, std::string * how) {
        const double t0 = now_ms();
        auto l = npu_lock_mt();
        struct Sync { llama_context * c; ~Sync() { llama_synchronize(c); } } sync{ctx_};
        llama_memory_t mem = llama_get_memory(ctx_);
        if (tgt == cur_) {
            llama_memory_seq_rm(mem, 0, prefix_len_[tgt], -1);
            *how = "keep";
        } else {
            llama_memory_clear(mem, true);
            auto it = saved_.find(tgt);
            if (it != saved_.end() && llama_state_seq_set_data(ctx_, it->second.data(), it->second.size(), 0) > 0) {
                *how = "restore";
            } else {
                std::string pre, post;
                split_prompt(tgt, &pre, &post);
                suffix_tmpl_[tgt] = post;
                std::vector<llama_token> tok(pre.size() + 16);
                int n = llama_tokenize(voc_, pre.c_str(), pre.size(), tok.data(), tok.size(), false, true);   // BOS is in the string
                tok.resize(std::max(0, n));
                for (size_t i = 0; i < tok.size(); i += 512) {
                    int m = (int)std::min<size_t>(512, tok.size() - i);
                    llama_decode(ctx_, llama_batch_get_one(tok.data() + i, m));
                }
                prefix_len_[tgt] = (int)tok.size();
                std::vector<uint8_t> st(llama_state_seq_get_size(ctx_, 0));
                st.resize(llama_state_seq_get_data(ctx_, st.data(), st.size(), 0));
                saved_[tgt] = std::move(st);
                *how = "prefill";
            }
            cur_ = tgt;
        }
        return now_ms() - t0;
    }

    // Stream a translation; on_piece gets each detokenised piece as it decodes.
    std::string translate(const std::string & src_text, const std::string & tgt,
                          const std::function<void(const std::string &)> & on_piece) {
        const std::string s = src_text + suffix_tmpl_[tgt];
        std::vector<llama_token> tok(s.size() + 16);
        int n = llama_tokenize(voc_, s.c_str(), s.size(), tok.data(), tok.size(), false, true);
        tok.resize(std::max(0, n));
        { auto l = npu_lock_mt(); llama_decode(ctx_, llama_batch_get_one(tok.data(), (int)tok.size())); llama_synchronize(ctx_); }
        std::string out;
        llama_sampler * smp = llama_sampler_init_greedy();
        // Runaway guard (soak test, 2026-10-31): on some short or garbled inputs the
        // model ignores the source and writes 1,000+ characters of unrelated text to
        // the token cap -- ~10 s of nonsense spoken, and the next utterance blocked
        // behind it. A translation is never far longer than its source and a single
        // sentence never contains a blank line, so cap and stop on both.
        std::vector<llama_token> src_tok(src_text.size() + 8);
        const int n_src = std::max(1, llama_tokenize(voc_, src_text.c_str(), src_text.size(), src_tok.data(), src_tok.size(), false, false));
        const int max_new = std::min(256, 16 + 3 * n_src);
        runaway_ = false;
        for (int i = 0; i < max_new; ++i) {
            std::string p;
            {
                auto l = npu_lock_mt();
                llama_token t = llama_sampler_sample(smp, ctx_, -1);
                if (llama_vocab_is_eog(voc_, t)) break;
                char buf[256]; int k = llama_token_to_piece(voc_, t, buf, sizeof buf, 0, false);
                if (k > 0 && (out + std::string(buf, k)).find("\n\n") != std::string::npos) { runaway_ = true; break; }
                if (i + 1 == max_new) runaway_ = true;
                if (k > 0) p.assign(buf, k);
                if (llama_decode(ctx_, llama_batch_get_one(&t, 1))) break;
                llama_synchronize(ctx_);
            }
            if (!p.empty()) { out += p; on_piece(p); }
        }
        llama_sampler_free(smp);
        return clean_mt_text(out, tgt);
    }
    bool last_was_cut() const { return runaway_; }   // the runaway guard ended the last translation
    bool official_prompt = false;  // --mt-prompt chip (pipeline.h mt_prompt, the default) | official (Hy-MT model card)
    size_t saved_bytes(const std::string & tgt) const { auto it = saved_.find(tgt); return it == saved_.end() ? 0 : it->second.size(); }
    ~MtEngine() { if (ctx_) llama_free(ctx_); if (model_) llama_model_free(model_); }
private:
    llama_model * model_ = nullptr; llama_context * ctx_ = nullptr; const llama_vocab * voc_ = nullptr;
    std::string cur_;
    std::map<std::string, int> prefix_len_;
    std::map<std::string, std::string> suffix_tmpl_;
    std::map<std::string, std::vector<uint8_t>> saved_;
    bool runaway_ = false;
};

// ── one utterance through the pipeline ───────────────────────────────────────
struct Utt {
    int uid = 0; std::string src, tgt;
    double audio_s = 0, t_start = 0, t_last = 0, t_detect = 0;
    double speech = -1;                             // Silero: share of the utterance that is speech (-1: off)
    double speech_s = 0;                            // Silero: seconds of it that are speech
    std::string skip;                               // why MT was skipped ("" = translated)
    std::shared_ptr<AsrJob> job;                    // the last (tail) segment
    std::vector<std::shared_ptr<AsrJob>> segs;      // segments cut at pauses while speaking
    bool speculative = false; int n_stale = 0;
    std::string text;                               // joined transcript
    std::string lid;                                // --auto-lang: detected language ("?" = none we know)
    double lid_margin = 0;
    std::string lid_asr;                            // the ASR's own pick when the script check overruled it
    bool too_fast = false;                          // text faster than speech (skipped unless --no-too-fast)
    int item = -1;                                  // replay: script line (0-based, repeats continue the count)
    double asr_done = -1;
    // filled downstream (absolute ms on g_t0)
    double t_mt_start = -1, t_mt_first = -1, t_clause1 = -1, t_voice1 = -1, mt_swap_ms = 0;
    std::string mt_how, mt_text;
    bool mt_cut = false;
};

struct Clause { std::shared_ptr<Utt> u; std::string text; bool last = false; };

// Text far faster than anyone speaks: ASR invented it (12 Chinese characters from 0.7 s of noise).
// zh / ko count Han and Hangul characters, en / vi count words (a Vietnamese word is a syllable).
// Limits are well above fast speech (~4 words/s en, ~6-7 syllables/s vi, ~6-7 characters/s zh/ko);
// fewer than 6 units never counts. Replays: stock sentences from 0.6-0.8 s of noise ran 11-15 words/s;
// "So, you are doing it." (0.9 s, real) ran ~6.
// The language the transcript's script says, within the pair A<->B; "" = cannot tell (keep the ASR's pick).
// The ASR picks the language from one logit before writing, and writes the right words even when that pick is
// wrong: English heard as Vietnamese came out as plain English (2026-11-15, "Why do you say hello again, bro?",
// margin 1.18). Hangul -> ko, Han -> zh. Latin: Vietnamese words nearly all carry its letters (ă â đ ê ô ơ ư,
// tone marks) and English never does, so no marked word at all -> en, a quarter or more marked -> vi.
static std::string script_lang(const std::string & t, const std::string & a, const std::string & b) {
    auto has = [&](const char * l) { return a == l || b == l; };
    int hangul = 0, han = 0, words = 0, marked = 0, letters = 0;
    bool in_word = false, word_marked = false;
    auto end_word = [&] { if (in_word) { ++words; marked += word_marked; } in_word = word_marked = false; };
    for (size_t i = 0; i < t.size();) {
        const unsigned char c0 = t[i];
        uint32_t cp = c0; int n = 1;
        if (c0 >= 0xF0 && i + 3 < t.size()) { cp = ((c0 & 7) << 18) | ((t[i+1] & 0x3F) << 12) | ((t[i+2] & 0x3F) << 6) | (t[i+3] & 0x3F); n = 4; }
        else if (c0 >= 0xE0 && i + 2 < t.size()) { cp = ((c0 & 0xF) << 12) | ((t[i+1] & 0x3F) << 6) | (t[i+2] & 0x3F); n = 3; }
        else if (c0 >= 0xC0 && i + 1 < t.size()) { cp = ((c0 & 0x1F) << 6) | (t[i+1] & 0x3F); n = 2; }
        i += n;
        const bool ascii = (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
        const bool latin_x = (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) || (cp >= 0x1E00 && cp <= 0x1EFF);
        if (ascii || latin_x) { in_word = true; word_marked |= latin_x; ++letters; continue; }
        if (cp == '\'' && in_word) continue;                       // don't, it's
        end_word();
        if ((cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F)) ++hangul;
        else if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF)) ++han;
    }
    end_word();
    if (hangul > 0 && hangul >= han && hangul >= words) return has("ko") ? "ko" : "";
    if (han > 0 && han > hangul && han >= words) return has("zh") ? "zh" : "";
    if (words == 0 || hangul + han > 0) return "";                 // nothing Latin, or mixed scripts
    if (has("vi") && has("en")) {
        if (marked > 0 && marked * 4 >= words) return "vi";
        if (marked == 0 && (words >= 2 || letters >= 5)) return "en";
        return "";
    }
    return has("vi") ? "vi" : "";                                  // zh<->vi, ko<->vi: Latin text is Vietnamese
}

static bool too_fast(const std::string & text, const std::string & lang, double secs) {
    int units = 0;
    if (lang == "zh" || lang == "ko") {
        for (size_t i = 0; i < text.size();) {
            const unsigned char c = text[i];
            const int len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            if (len == 3 && i + 2 < text.size()) {
                const uint32_t cp = ((c & 0x0F) << 12) | ((text[i + 1] & 0x3F) << 6) | (text[i + 2] & 0x3F);
                if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7A3)) ++units;   // Han, Hangul syllables
            }
            i += len;
        }
    } else {
        std::istringstream is(text); std::string w;
        while (is >> w) if (std::any_of(w.begin(), w.end(), [](char ch) { return std::isalnum((unsigned char)ch) || (unsigned char)ch >= 0x80; })) ++units;
    }
    if (units < 6) return false;
    const double limit = lang == "zh" || lang == "ko" ? 12.0 : lang == "vi" ? 8.0 : 7.0;
    return units / std::max(secs, 0.25) > limit;
}

int main(int argc, char ** argv) {
    std::string script, asr_gguf, mmproj, mt_gguf, voices_dir = "voices", espeak = ".";
    std::string out_jsonl = "mono.jsonl", out_wav = "mono_out.wav";
    int spec_ms = 120, gap_ms = 1500, n_threads = 4, repeat = 1, pause_ms = 250;
    double min_seg_s = 2.5, pause_rel = 0.15, max_temp = 90;
    std::string asr_dev = "GPUOpenCL", asr_enc_dev = "GPUOpenCL", segment_langs = "en,vi,ko";
    bool asr_fallback = false, asr_fallback_eager = false;
    bool live = false, duplex = false, out_wav_set = false;
    int auto_lang = -1;   // ASR detects the source language; default on for --live, off for replay
    // voice_communication: the preset that works live on the OnePlus 13 (2026-11-07: with
    // voice_recognition speech was not picked up; this one adds Android's AEC + noise suppression)
    std::string pair = "en,vi", preset = "voice_communication", control, rec_wav;
    int mute_tail_ms = 300;
    std::string mt_prompt_style = "chip";   // pipeline.h mt_prompt(), source in <source> tags
    std::string esp_dev, esp_modes = "en-vi,zh-vi,ko-vi";
    int esp_mode = 0;
    std::string onset_floor_dbfs;   // --vad-onset-floor; live default -45 dBFS, replay default off
    std::string mt_dev = "HTP0";    // --mt-dev; ASR on another Hexagon device (HTP1) = its own session
    std::string silero_path;        // --silero MODEL.onnx: skip utterances that hold no speech
    int first_words = 5;            // --first-words: speak the first chunk after this many words even
                                    // without punctuation (0 = wait for the clause); 2 s budget
    std::string asr_context;        // --asr-context TEXT: words/phrases to bias the ASR towards (system turn)
    bool asr_context_set = false;
    std::string save_wav_dir;       // --save-wav DIR: every decoded ASR clip as DIR/asr_NNNNN.wav + DIR/index.tsv
    bool too_fast_filter = true;    // --no-too-fast: translate text faster than speech anyway (still logged as "too_fast")
    double speech_min = 0.4;        // --speech-min: share of Silero windows that must be speech. Replays:
                                    // real phrases 0.50-1.00, noise hallucinations mostly 0.00-0.36
    double speech_min_s = 0.25;     // --speech-min-s: ...or this much speech in seconds. Short phrases with long quiet
                                    // padding (Round 3 Vietnamese) share only 0.26-0.39 but hold 0.27-2.0 s of speech;
                                    // the noise hallucinations of that run held 0.0 s (2026-11-15)
    // TTS voices (TTS_REPORT.md, 2026-10-18): VI CakeByVPBank Piper v3 speaker 2 "Quang Huy", EN ryan-medium (ryan-high
    // until 2026-11-16: same speaker, 640 vs 105 ms per first clause on the phone),
    // ZH huayan, KO YJin1983 female. --voice LANG=NAME[:SID] replaces one (e.g. vi=vi_VN-vais1000-medium).
    std::map<std::string, std::string> voices = {
        {"en", "en_US-ryan-medium"}, {"vi", "vi_VN-csa-voice-piper-v3-medium:2"},
        {"zh", "zh_CN-huayan-medium"}, {"ko", "piper_ko_female_v1"}};
    VadConfig vcfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if      (a == "--script")  script = next();
        else if (a == "--asr")     asr_gguf = next();
        else if (a == "--mmproj")  mmproj = next();
        else if (a == "--mt")      mt_gguf = next();
        else if (a == "--voices")  voices_dir = next();
        else if (a == "--espeak-data") espeak = next();
        else if (a == "--out")     out_jsonl = next();
        else if (a == "--out-wav") { out_wav = next(); out_wav_set = true; }
        else if (a == "--live")    live = true;
        else if (a == "--pair")    pair = next();
        else if (a == "--preset")  preset = next();
        else if (a == "--duplex")  duplex = true;
        else if (a == "--mute-tail-ms") mute_tail_ms = std::stoi(next());
        else if (a == "--control") control = next();
        else if (a == "--rec")     rec_wav = next();
        else if (a == "--mt-prompt") mt_prompt_style = next();
        else if (a == "--auto-lang") auto_lang = 1;
        else if (a == "--esp")     esp_dev = next();
        else if (a == "--esp-modes") esp_modes = next();
        else if (a == "--esp-mode") esp_mode = std::stoi(next());
        else if (a == "--volume-file") g_volume_file = next();
        else if (a == "--no-auto-lang") auto_lang = 0;
        else if (a == "--spec-ms") spec_ms = std::stoi(next());
        else if (a == "--gap-ms")  gap_ms = std::stoi(next());
        else if (a == "--hangover-ms") vcfg.hangover_ms = std::stoi(next());
        else if (a == "--vad-onset-floor") onset_floor_dbfs = next();   // dBFS, or "off"
        else if (a == "--silero") silero_path = next();
        else if (a == "--speech-min") speech_min = std::atof(next().c_str());
        else if (a == "--speech-min-s") speech_min_s = std::atof(next().c_str());
        else if (a == "--no-too-fast") too_fast_filter = false;
        else if (a == "--first-words") first_words = std::stoi(next());
        else if (a == "--threads") n_threads = std::stoi(next());
        else if (a == "--repeat")  repeat = std::stoi(next());
        else if (a == "--asr-dev") asr_dev = next();
        else if (a == "--mt-dev")  mt_dev = next();
        else if (a == "--asr-enc-dev") asr_enc_dev = next();
        else if (a == "--asr-fallback") asr_fallback = true;
        else if (a == "--asr-fallback-eager") asr_fallback = asr_fallback_eager = true;
        else if (a == "--segment-langs") segment_langs = next();    // "" = one-shot for every language
        else if (a == "--pause-ms") pause_ms = std::stoi(next());
        else if (a == "--min-seg") min_seg_s = std::atof(next().c_str());
        else if (a == "--max-temp") max_temp = std::atof(next().c_str());
        else if (a == "--asr-context") { asr_context = next(); asr_context_set = true; }
        else if (a == "--save-wav") save_wav_dir = next();
        else if (a == "--voice") {
            const std::string v = next(); const size_t e = v.find('=');
            if (e == std::string::npos || !lang_names().count(v.substr(0, e))) { std::fprintf(stderr, "--voice wants LANG=NAME[:SID]\n"); return 2; }
            voices[v.substr(0, e)] = v.substr(e + 1);
        }
    }
    {
        const size_t c = pair.find(',');
        if (c != std::string::npos) { g_src = pair.substr(0, c); g_tgt = pair.substr(c + 1); }
    }
    if (auto_lang < 0) auto_lang = live ? 1 : 0;
    {   // --esp-modes "en-vi,zh-vi,ko-vi": mode N = the N-th pair
        std::istringstream is(esp_modes); std::string m;
        while (std::getline(is, m, ',')) {
            const size_t d = m.find('-');
            if (d == std::string::npos || !lang_names().count(m.substr(0, d)) || !lang_names().count(m.substr(d + 1))) {
                std::fprintf(stderr, "--esp-modes: bad pair '%s' (want SRC-TGT, e.g. en-vi)\n", m.c_str()); return 2;
            }
            g_esp_modes.push_back({m.substr(0, d), m.substr(d + 1)});
        }
    }
    if (esp_mode && !esp_set_mode(esp_mode)) { std::fprintf(stderr, "--esp-mode %d: no such mode in --esp-modes\n", esp_mode); return 2; }
    if (!esp_dev.empty() && !live) { std::fprintf(stderr, "--esp needs --live\n"); return 2; }
    const bool pair_ok = lang_names().count(g_src) && lang_names().count(g_tgt) && g_src != g_tgt;
    if (mt_prompt_style != "official" && mt_prompt_style != "chip") { std::fprintf(stderr, "--mt-prompt must be official or chip\n"); return 2; }
    if ((script.empty() && !live) || asr_gguf.empty() || mmproj.empty() || mt_gguf.empty() || !pair_ok) {
        std::fprintf(stderr, "usage: %s (--script FILE(wav src tgt per line) | --live) --asr GGUF --mmproj GGUF --mt GGUF\n"
                             "  [--voices DIR] [--espeak-data DIR] [--out JSONL] [--out-wav WAV]\n"
                             "  [--spec-ms 120] [--gap-ms 1500] [--hangover-ms 250] [--threads 4] [--repeat N]\n"
                             "  [--vad-onset-floor DBFS|off (live default -45)] [--silero silero_vad.onnx] [--speech-min 0.4] [--speech-min-s 0.25] [--no-too-fast]\n"
                             "  [--asr-dev GPUOpenCL|HTP0|HTP1] [--mt-dev HTP0|HTP1] [--asr-enc-dev GPUOpenCL] [--asr-fallback | --asr-fallback-eager]\n"
                             "  [--segment-langs en,vi,ko] [--pause-ms 250] [--min-seg 2.5] [--max-temp 90]\n"
                             "  [--mt-prompt official|chip] [--auto-lang | --no-auto-lang]\n"
                             "  [--asr-context \"log, file, ...\"] [--save-wav DIR] [--voice LANG=NAME[:SID] (in --voices)]\n"
                             "  live: [--pair en,vi] [--preset voice_communication|voice_recognition|camcorder|generic]\n"
                             "        [--duplex] [--mute-tail-ms 300] [--control FILE (default stdin)] [--rec MIC.wav]\n"
                             "        [--esp DEV] [--esp-modes en-vi,zh-vi,ko-vi] [--esp-mode N] [--volume-file volume.txt]\n", argv[0]);
        return 2;
    }
    if (live && !g_volume_file.empty()) {   // the level from the last run, if saved
        std::ifstream f(g_volume_file); int v;
        if (f >> v) g_volume = std::max(0, std::min(VOL_MAX, v));
        std::printf("volume %d/%d (%s)\n", g_volume.load(), VOL_MAX, g_volume_file.c_str());
    }

    // timeline: every script item back to back, --gap-ms of silence between
    struct Seg { size_t begin, end; std::string src, tgt; };
    std::vector<float> timeline;
    std::vector<Seg> segs;
    if (!live) {
        std::vector<std::array<std::string, 3>> items;
        { std::ifstream f(script); std::string wav, src, tgt; while (f >> wav >> src >> tgt) items.push_back({wav, src, tgt}); }
        for (int r = 0; r < repeat; ++r) for (auto & it : items) {
            const std::string & wav = it[0], & src = it[1], & tgt = it[2];
            std::vector<float> pcm;
            if (!read_wav16k(wav, &pcm)) { std::fprintf(stderr, "bad wav %s\n", wav.c_str()); return 1; }
            segs.push_back({timeline.size(), timeline.size() + pcm.size(), src, tgt});
            timeline.insert(timeline.end(), pcm.begin(), pcm.end());
            timeline.insert(timeline.end(), (size_t)gap_ms * 16, 0.f);
        }
    }
    auto seg_at = [&](size_t sample) -> const Seg & {
        for (auto & s : segs) if (sample < s.end + (size_t)gap_ms * 16) return s;
        return segs.back();
    };

    // One instance at a time. Each loads ~4 GB; a replay started while the live translator ran
    // exhausted memory, the OOM killer took system_server and the kernel panicked (2026-11-10).
    // flock is released by the kernel when the process ends, crashes included.
    {
        const char * lock_path = "/data/local/tmp/s2st_mono.lock";
        const int lf = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (lf >= 0 && flock(lf, LOCK_EX | LOCK_NB) != 0) {
            char pid[32] = {0};
            if (pread(lf, pid, sizeof pid - 1, 0) < 0) pid[0] = 0;
            std::fprintf(stderr, "another s2st_mono is running (pid %s): two model sets do not fit in memory\n", pid);
            return 4;
        }
        if (lf >= 0 && ftruncate(lf, 0) == 0) dprintf(lf, "%d", (int)getpid());   // fd stays open: lock held
    }
    if (!esp_dev.empty()) {   // serve the ESP from now on: watchdog and mode presses during the load
        if (!esp_open(esp_dev)) { std::fprintf(stderr, "cannot open --esp %s: %s\n", esp_dev.c_str(), std::strerror(errno)); return 1; }
        std::thread(esp_loop).detach();
    }
    // Two Hexagon sessions on the one NPU: ASR and MT no longer share session state, so no common lock
    // (the 2026-11-07 race was two threads in one session). The backend creates HTP0..HTPn-1 on request.
    g_npu_shared = asr_dev == mt_dev;
    if ((asr_dev == "HTP1" || mt_dev == "HTP1") && !getenv("GGML_HEXAGON_DEVICES")) setenv("GGML_HEXAGON_DEVICES", "2", 1);
    std::fprintf(stderr, "npu: ASR on %s, MT on %s, %s\n", asr_dev.c_str(), mt_dev.c_str(),
                 g_npu_shared ? "one session, one lock (ASR first)" : "separate sessions, no shared lock");
    llama_backend_init();
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    AsrEngine asr, asr_fb;
    MtEngine mt;
    if (!asr.load(asr_gguf.c_str(), mmproj.c_str(), n_threads, asr_dev.c_str(), asr_enc_dev.c_str())) { std::fprintf(stderr, "ASR load failed\n"); return 1; }
    // NaN guard fallback: a second copy of the decoder on the GPU (~1.1 GB), used only when the
    // primary (NPU) decode produces non-finite logits -- about 1 in several hundred utterances since
    // the NPU lock (WORKLOG §20, §24). It shares the primary's audio encoder (saves ~0.9 GB of GPU
    // memory; the two engines run on the same thread, one after the other).
    //   --asr-fallback        load the decoder at the first NaN (that utterance waits a few seconds;
    //                         it stays loaded: NaNs come in bursts when the NPU is hot)
    //   --asr-fallback-eager  load it now (the old behaviour; ~1.1 GB more for the whole session)
    // Stock phones keep zram, not our 10 GB swap file, and ~7 GB of this process is NPU/GPU memory
    // that cannot be swapped, so the margin matters (WORKLOG §24).
    auto load_fallback = [&]() {
        const double t0 = now_ms();
        const bool ok = asr_fb.load(asr_gguf.c_str(), mmproj.c_str(), n_threads, "GPUOpenCL", asr_enc_dev.c_str(), &asr);
        std::fprintf(stderr, "[asr] GPU fallback decoder %s in %.0f ms\n", ok ? "loaded" : "FAILED to load", now_ms() - t0);
        return ok;
    };
    if (asr_fallback_eager && !load_fallback()) { std::fprintf(stderr, "ASR fallback load failed\n"); return 1; }
    if (asr_context_set) { asr.set_context(asr_context); asr_fb.set_context(asr_context);
                           std::printf("asr context: \"%s\"\n", asr_context.c_str()); }
    if (!mt.load(mt_gguf.c_str(), n_threads, mt_dev.c_str())) { std::fprintf(stderr, "MT load failed\n"); return 1; }
    SileroVad silero;
    if (!silero_path.empty() && !silero.load(silero_path)) return 1;
    std::vector<float> speech_p;   // Silero speech probability per 32 ms window, from sample 0 on
    mt.official_prompt = mt_prompt_style == "official";
    std::map<std::string, std::unique_ptr<Tts>> tts;
    auto voice_for = [&](const std::string & lang) -> Tts * {
        auto & p = tts[lang];
        if (!p) {
            const std::string & spec = voices.at(lang);           // NAME or NAME:SID
            const size_t c = spec.rfind(':');
            const std::string b = voices_dir + "/" + spec.substr(0, c);
            p = Tts::create(b + ".onnx", b + ".onnx.json", n_threads, espeak);
            if (c != std::string::npos) p->set_speaker_id(std::stoll(spec.substr(c + 1)));
            std::printf("voice %s: %s%s\n", lang.c_str(), spec.c_str(), p->multi_speaker() ? " (multi-speaker)" : "");
        }
        return p.get();
    };
    if (live) {
        // Any direction can be chosen at run time: load every voice and prefill every
        // target's MT prompt now, then run each stage once (first GPU inference
        // compiles kernels, ~4 s).
        const double tw = now_ms();
        std::string how;
        for (auto & l : lang_names()) { voice_for(l.first); mt.prepare(l.first, &how); }
        std::vector<float> clip(16000);
        for (size_t i = 0; i < clip.size(); ++i) clip[i] = 0.01f * std::sin(i * 0.05f);
        asr.run(clip, auto_lang ? std::string() : g_src, nullptr, nullptr, {g_src, g_tgt});
        if (asr_fb.loaded()) asr_fb.run(clip, auto_lang ? std::string() : g_src, nullptr, nullptr, {g_src, g_tgt});
        mt.prepare(g_tgt, &how);
        mt.translate("warm up", g_tgt, [](const std::string &) {});
        voice_for(g_tgt)->synth_text("warm up", g_tgt);
        std::printf("warm-up %.0f ms\n", now_ms() - tw);
    }
    for (auto & s : segs) voice_for(s.tgt);   // load voices up front, not on the clock
    { std::string how; for (auto & s : segs) mt.prepare(s.tgt, &how); }   // warm every target's prefix
    if (!live) {
        // First inference on a fresh Adreno context compiles kernels (~4 s); pay it
        // here, not on the first utterance. One short clip per source language,
        // and one translation, so every code path has run once.
        std::map<std::string, bool> seen;
        const double tw = now_ms();
        for (auto & s : segs) {
            if (seen[s.src]) continue;
            seen[s.src] = true;
            std::vector<float> clip(timeline.begin() + s.begin, timeline.begin() + std::min(s.end, s.begin + 16000));
            asr.run(clip, s.src);
            if (asr_fb.loaded()) asr_fb.run(clip, s.src);
        }
        std::string how;
        mt.prepare(segs[0].tgt, &how);
        mt.translate("warm up", segs[0].tgt, [](const std::string &) {});
        voice_for(segs[0].tgt)->synth_text("warm up", segs[0].tgt);
        std::printf("warm-up %.0f ms\n", now_ms() - tw);
    }
    std::printf("loaded: %zu items, %.1f s timeline, voices %zu, ASR decoder %s (encoder %s)%s, segmenting [%s]\n",
                segs.size(), timeline.size() / 16000.0, tts.size(), asr_dev.c_str(), asr_enc_dev.c_str(),
                asr_fallback_eager ? " + GPU fallback" : asr_fallback ? " + GPU fallback (on first NaN)" : "", segment_langs.c_str());

    Mic mic; Speaker speaker; WavWriter rec;
    if (live) {
        if (!speaker.open()) { std::fprintf(stderr, "cannot open the speaker\n"); return 1; }
        if (!rec_wav.empty() && !rec.open(rec_wav, 16000)) { std::fprintf(stderr, "cannot write %s\n", rec_wav.c_str()); return 1; }
        std::signal(SIGINT, on_signal); std::signal(SIGTERM, on_signal);
        FILE * cf = control.empty() ? stdin : std::fopen(control.c_str(), "r");
        if (!cf) { std::fprintf(stderr, "cannot open --control %s\n", control.c_str()); return 1; }
        std::thread(control_loop, cf).detach();
    }

    Queue<std::shared_ptr<AsrJob>> asr_q;
    Queue<std::shared_ptr<Utt>> mt_q;
    Queue<Clause> tts_q;
    std::vector<std::shared_ptr<Utt>> done;
    std::mutex done_m;
    std::vector<float> out_audio;   // 22.05 kHz, laid out on the timeline
    double play_until_ms = 0;

    g_t0 = clk::now();

    // ASR thread: one GPU, jobs in order; a job made stale before it starts is skipped
    std::atomic<int> asr_pending{0}, n_nan{0}, n_fallback{0};
    std::thread asr_th([&] {
        std::shared_ptr<AsrJob> j;
        while (asr_q.pop(&j)) {
            if (j->stale || j->empty) { j->done = true; --asr_pending; continue; }
            j->t_start = now_ms();
            bool nan = false;
            j->text = asr.run(j->audio, j->src, &nan, &j->lang, j->cands, &j->lid_margin, &j->timing);
            {   // test hook: S2ST_TEST_NAN_UID=N treats job N as a NaN decode (exercises the fallback path)
                static const char * tn = std::getenv("S2ST_TEST_NAN_UID");
                if (tn && std::atoi(tn) == j->uid) nan = true;
            }
            if (nan) {
                j->nan = true; ++n_nan;
                static bool fb_failed = false;     // one load attempt; a failed load is not retried per utterance
                if (asr_fallback && !asr_fb.loaded() && !fb_failed) fb_failed = !load_fallback();
                if (asr_fb.loaded()) { j->text = asr_fb.run(j->audio, j->src, nullptr, &j->lang, j->cands, &j->lid_margin); j->fallback = true; ++n_fallback; }
                std::fprintf(stderr, "[asr] non-finite logits on job %d%s\n", j->uid, j->fallback ? ", re-ran on GPU" : ", dropped");
            }
            j->t_done = now_ms();
            if (!save_wav_dir.empty()) {   // the exact clip the ASR decoded, and what it heard
                static int n_saved = 0;
                char name[64]; std::snprintf(name, sizeof name, "asr_%05d.wav", n_saved++);
                { WavWriter w; std::vector<int16_t> pcm(j->audio.size());
                  for (size_t k = 0; k < pcm.size(); ++k) pcm[k] = (int16_t)std::lround(std::max(-1.f, std::min(1.f, j->audio[k])) * 32767.f);
                  if (w.open(save_wav_dir + "/" + name, 16000)) w.write(pcm); }
                std::string t = j->text; for (char & c : t) if (c == '\t' || c == '\n') c = ' ';
                std::ofstream(save_wav_dir + "/index.tsv", std::ios::app) << name << '\t' << j->uid << '\t' << j->src << '\t' << j->lang << '\t' << t << '\n';
            }
            j->done = true;
            --asr_pending;
        }
    });

    // MT thread: utterances in order; waits for its transcript, swaps the prompt
    // KV to the target, streams clauses to TTS
    std::thread mt_th([&] {
        std::shared_ptr<Utt> u;
        while (mt_q.pop(&u)) {
            auto all_done = [&] {
                for (auto & j : u->segs) if (!j->done) return false;
                return (bool)u->job->done;
            };
            while (!all_done()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            for (auto & j : u->segs) {
                if (!j->text.empty()) u->text += (u->text.empty() ? "" : " ") + j->text;
                u->asr_done = std::max(u->asr_done, j->t_done);
            }
            if (!u->job->text.empty()) u->text += (u->text.empty() ? "" : " ") + u->job->text;
            u->asr_done = std::max(u->asr_done, u->job->t_done);
            if (auto_lang) {
                // the utterance's language: what the longest piece that has words was heard as
                const AsrJob * best = nullptr;
                for (auto & j : u->segs) if (!j->text.empty() && (!best || j->audio.size() > best->audio.size())) best = j.get();
                if (!u->job->text.empty() && (!best || u->job->audio.size() > best->audio.size())) best = u->job.get();
                u->lid = best && !best->lang.empty() ? best->lang : "?";
                u->lid_margin = best ? best->lid_margin : 0;
                if (live) {   // the script of what was written overrules a wrong pick (see script_lang)
                    const std::string by_script = script_lang(u->text, u->src, u->tgt);
                    if (!by_script.empty() && by_script != u->lid) { u->lid_asr = u->lid; u->lid = by_script; }
                }
                // live, pair A<->B: heard B -> translate B to A; anything else -> the
                // current direction (en<->vi: Vietnamese -> English, everything else -> Vietnamese)
                if (live && u->lid == u->tgt) std::swap(u->src, u->tgt);
            }
            // Nothing to translate (noise, a breath, a NaN-cleared decode): skip MT. Given an
            // empty <source>, Hy-MT recites its instructions ("Lưu ý nghiêm ngặt: 1. Dịch...",
            // 2026-11-09). Any non-ASCII byte counts as a word: vi/zh/ko letters.
            if (std::none_of(u->text.begin(), u->text.end(), [](char ch) { return std::isalnum((unsigned char)ch) || (unsigned char)ch >= 0x80; }))
                u->skip = "no words";
            // ASR makes fluent stock sentences out of noise ("The first two were released in 2009 and
            // 2010", 2026-11-09): skip what Silero hears no speech in, and text far faster than speech.
            else if (u->speech >= 0 && u->speech < speech_min && u->speech_s < speech_min_s)
                u->skip = "no speech";
            else if ((u->too_fast = too_fast(u->text, auto_lang ? u->lid : u->src, (u->t_last - u->t_start) / 1000.0)) && too_fast_filter)
                u->skip = "too fast";
            if (!u->skip.empty()) {
                u->mt_how = "skip";
                tts_q.push({u, "", true});
                continue;
            }
            u->t_mt_start = now_ms();
            u->mt_swap_ms = mt.prepare(u->tgt, &u->mt_how);
            ClauseChunker ch(14, 160, first_words);
            std::string c;
            u->mt_text = mt.translate(u->text, u->tgt, [&](const std::string & piece) {
                if (u->t_mt_first < 0) u->t_mt_first = now_ms();
                std::string d = piece;
                while (ch.push(d, &c)) {   // push("") rescans for a further clause
                    d.clear();
                    if (u->t_clause1 < 0) u->t_clause1 = now_ms();
                    tts_q.push({u, clean_mt_text(c, u->tgt), false});
                }
            });
            u->mt_cut = mt.last_was_cut();
            if (ch.flush(&c)) { if (u->t_clause1 < 0) u->t_clause1 = now_ms(); tts_q.push({u, clean_mt_text(c, u->tgt), false}); }
            tts_q.push({u, "", true});
        }
        tts_q.close();
    });

    // TTS thread: synthesise each clause, queue it on the output timeline
    std::thread tts_th([&] {
        Clause c;
        while (tts_q.pop(&c)) {
            if (c.last) {
                if (live && c.u->mt_how == "skip") {
                    std::printf("[%d] %.1fs: %s (speech %.2f), not translated%s%s\n", c.u->uid, c.u->audio_s, c.u->skip.c_str(),
                                c.u->speech, c.u->text.empty() ? "" : "\n    heard: ", c.u->text.c_str());
                    std::fflush(stdout);
                } else if (live) {
                    auto & u = *c.u;
                    std::printf("[%d] %s->%s%s %.1fs  mt1 %.0f ms  voice1 %.0f ms%s\n    heard: %s\n    said:  %s\n",
                                u.uid, u.src.c_str(), u.tgt.c_str(), auto_lang ? (" (heard " + u.lid + (u.lid_asr.empty() ? "" : ", ASR said " + u.lid_asr) + ")").c_str() : "", u.audio_s,
                                u.t_mt_first < 0 ? -1 : u.t_mt_first - u.t_last, u.t_voice1 < 0 ? -1 : u.t_voice1 - u.t_last,
                                u.mt_cut ? "  (MT cut by runaway guard)" : "", u.text.c_str(), u.mt_text.c_str());
                    std::fflush(stdout);
                }
                std::lock_guard<std::mutex> l(done_m); done.push_back(c.u); continue;
            }
            if (c.text.empty()) continue;
            TtsResult r = voice_for(c.u->tgt)->synth_text(c.text, c.u->tgt);
            if (!r.ok) continue;
            const double t = now_ms();
            if (c.u->t_voice1 < 0) c.u->t_voice1 = t;
            if (live) {
                // VITS clips open with near-silence: start ~50 ms before the first audible sample
                const size_t skip = r.first_voice_ix > 1102 ? (size_t)r.first_voice_ix - 1102 : 0;
                speaker.play(std::vector<float>(r.pcm.begin() + std::min(skip, r.pcm.size()), r.pcm.end()));
                if (!out_wav_set) continue;
            }
            // a speaker plays clauses back to back from when each one exists
            const double start = std::max(t, play_until_ms);
            const size_t at = (size_t)(start * 22.05);
            if (out_audio.size() < at + r.pcm.size()) out_audio.resize(at + r.pcm.size(), 0.f);
            std::copy(r.pcm.begin(), r.pcm.end(), out_audio.begin() + at);
            play_until_ms = start + r.pcm.size() / 22.05;
        }
    });

    // hottest NSP (NPU) and CPU thermal zones, in C -- the run stops above --max-temp
    std::vector<std::pair<std::string, bool>> zones;   // path, is_nsp
    for (int z = 0; z < 200; ++z) {
        std::ifstream t("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/type");
        std::string ty;
        if (!(t >> ty)) continue;
        if (ty.rfind("nsp", 0) == 0 || ty.rfind("cpu", 0) == 0)
            zones.push_back({"/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp", ty.rfind("nsp", 0) == 0});
    }
    auto hottest = [&](double * nsp, double * cpu) {
        *nsp = *cpu = 0;
        for (auto & z : zones) { std::ifstream f(z.first); long v = 0; if (f >> v) (z.second ? *nsp : *cpu) = std::max(z.second ? *nsp : *cpu, v / 1000.0); }
    };
    double peak_nsp = 0, peak_cpu = 0;
    bool thermal_stop = false;
    int hot_s = 0;                         // consecutive seconds over --max-temp

    // capture: replay the timeline in 20 ms frames on the wall clock
    if (live) vcfg.calibrate_ms = 500;   // learn the room before the first onset (stay quiet for half a second)
    // Quietest sound that may start an utterance. Live default -45 dBFS: ASR made whole sentences out of
    // noise ("The first two were released in 2009 and 2010", 2026-11-09). Speech here runs about -30 to
    // -10 dBFS; on the recorded sessions -45 drops one 0.5 s blip and splits no sentence, -35 cuts speech.
    if (onset_floor_dbfs.empty()) onset_floor_dbfs = live ? "-45" : "off";
    vcfg.onset_floor = onset_floor_dbfs == "off" ? 0.0 : std::pow(10.0, std::atof(onset_floor_dbfs.c_str()) / 20.0);
    Vad vad(vcfg);
    const size_t frame = 320;
    int uid = 0;
    std::shared_ptr<AsrJob> spec;          // speculative tail job for the open utterance
    int n_stale = 0;
    // per-language segmenting state for the open utterance
    std::vector<std::shared_ptr<AsrJob>> cut_jobs;
    std::vector<double> frame_rms;         // one per 20 ms frame of vad.buffer()
    size_t committed = 0;                  // samples of vad.buffer() already sent to ASR
    bool was_speaking = false;
    const int pause_frames = std::max(1, pause_ms / 20);
    const size_t min_seg = (size_t)(min_seg_s * 16000);
    auto segments = [&](const std::string & lang) {
        return !lang.empty() && ("," + segment_langs + ",").find("," + lang + ",") != std::string::npos;
    };
    auto push_job = [&](std::shared_ptr<AsrJob> j) { ++asr_pending; asr_q.push(std::move(j)); };
    std::string open_src = g_src, open_tgt = g_tgt;   // live: direction latched when speech starts
    std::vector<float> part; std::vector<int16_t> raw;
    double mute_until = -1; bool muted = false;
    if (live) {
        if (!mic.open(preset)) { std::fprintf(stderr, "cannot open the microphone\n"); std::fflush(stderr); std::_Exit(3); }   // not a rest (exit 0)
        g_t0 = clk::now();   // sample time 0 = now
        std::printf("LISTENING %s -> %s%s (preset %s, %s). Type s to swap, 'vi en' to set, q to quit.\n",
                    g_src.c_str(), g_tgt.c_str(),
                    auto_lang ? (", auto: speak either, " + g_tgt + " is translated to " + g_src).c_str() : "", preset.c_str(), duplex ? "full duplex" : "half duplex: mic off while speaking");
        std::fflush(stdout);
        if (g_esp_fd >= 0) esp_ready();   // answers the mode now: ready
    }
    for (size_t o = 0; !thermal_stop; o += frame) {
        if (live) {
            if (g_quit || !mic.read(&part, &raw, frame)) break;
            rec.write(raw);
        } else {
            if (o >= timeline.size()) break;
            const double t_frame_end = (o + frame) / 16.0;
            while (now_ms() < t_frame_end) std::this_thread::sleep_for(std::chrono::microseconds(500));
            part.assign(timeline.begin() + o, timeline.begin() + std::min(timeline.size(), o + frame));
        }

        if (o % 16000 < frame) {   // once a second; stop only when it stays hot (single readings spike for ~1 s)
            double nsp, cpu; hottest(&nsp, &cpu);
            peak_nsp = std::max(peak_nsp, nsp); peak_cpu = std::max(peak_cpu, cpu);
            hot_s = (nsp > max_temp || cpu > max_temp) ? hot_s + 1 : 0;
            if (hot_s >= 3) {
                std::fprintf(stderr, "THERMAL STOP at %.0f s: NSP %.1f C, CPU %.1f C (limit %.0f, 3 s)\n", o / 16000.0, nsp, cpu, max_temp);
                esp_send_char('H');   // the ESP shows "too hot"; the supervisor restarts once cool
                thermal_stop = true;
            }
        }

        if (live && !duplex) {   // half duplex: do not listen to our own voice
            // ...and do not start talking over the user: muting mid-sentence dropped the
            // middle of it and paused the end-of-speech timer (2.4 s close, 2026-11-07)
            speaker.hold(vad.speaking());
            if (speaker.busy()) mute_until = now_ms() + mute_tail_ms;
            muted = now_ms() < mute_until;
        }
        if (silero.ok()) {       // silence while muted: our own voice is not speech, and window k stays at k * 32 ms
            static const std::vector<float> zeros(frame, 0.f);
            silero.feed(muted ? zeros.data() : part.data(), muted ? zeros.size() : part.size(), &speech_p);
        }
        if (muted) continue;
        auto ev = vad.feed(part, o / 16.0);

        if (vad.speaking()) {
            if (!was_speaking) {
                cut_jobs.clear(); frame_rms.clear(); committed = 0; get_dir(&open_src, &open_tgt);
                // the buffer starts with the VAD's pre-roll: give it frame levels too, so
                // frame index f stays at buffer offset f * frame for the pause cuts below
                const std::vector<float> & b = vad.buffer();
                for (size_t s = 0; s + frame <= vad.lead(); s += frame) {
                    double acc = 0; for (size_t k = s; k < s + frame; ++k) acc += (double)b[k] * b[k];
                    frame_rms.push_back(std::sqrt(acc / frame));
                }
            }
            double acc = 0; for (float v : part) acc += (double)v * v;
            frame_rms.push_back(std::sqrt(acc / part.size()));
            const std::vector<float> & buf = vad.buffer();
            const std::string & src = live ? open_src : seg_at(o).src;
            const std::string job_src = auto_lang ? std::string() : src;   // "" = ASR detects it
            const std::vector<std::string> job_cands = {src, live ? open_tgt : seg_at(o).tgt};   // auto: the pair
            const int sil = vad.silence_ms();

            // Cut at the latest real pause once enough speech is uncovered and the
            // decoder is idle. "Quiet" is relative to this utterance's level: gaps
            // between words never reach the VAD's noise-floor threshold.
            if (segments(src) && (!live || !auto_lang || segments(open_tgt)) && !spec && asr_pending == 0 && buf.size() >= committed + min_seg) {
                std::vector<double> srt(frame_rms); std::sort(srt.begin(), srt.end());
                const double thr = std::max(vad.noise_floor() * vcfg.offset_ratio, pause_rel * srt[srt.size() * 3 / 4]);
                const int first = (int)((committed + min_seg) / frame);
                // Scan back for the most recent *closed* pause (speech resumed after it);
                // an ongoing quiet stretch at the end is the speculative tail's job.
                int f = (int)frame_rms.size() - 1, cut_frame = -1;
                while (f >= 0 && frame_rms[f] < thr) --f;
                for (int run = 0, run_end = -1; f >= first; --f) {
                    if (frame_rms[f] < thr) { if (run++ == 0) run_end = f; continue; }
                    if (run >= pause_frames) { cut_frame = run_end - run / 2; break; }   // middle of the pause
                    run = 0;
                }
                if (cut_frame > 0 && (size_t)cut_frame * frame < buf.size()) {
                    auto j = std::make_shared<AsrJob>();
                    j->uid = uid; j->src = job_src; j->cands = job_cands;
                    j->audio.assign(buf.begin() + committed, buf.begin() + (size_t)cut_frame * frame);
                    committed = (size_t)cut_frame * frame;
                    cut_jobs.push_back(j);
                    push_job(j);
                }
            }

            if (!spec && spec_ms > 0 && sil >= spec_ms) {
                // quiet long enough: decode the uncovered remainder now, inside the hangover
                spec = std::make_shared<AsrJob>();
                spec->uid = uid; spec->src = job_src; spec->cands = job_cands;
                const size_t end = buf.size() - std::min(buf.size(), (size_t)sil * 16);
                if (end > committed) spec->audio.assign(buf.begin() + committed, buf.begin() + end);
                // a sliver after the last cut costs a full decode for no words
                double peak = 0; for (float v : spec->audio) peak = std::max(peak, (double)std::fabs(v));
                spec->empty = !cut_jobs.empty() && (spec->audio.size() < 4800 || peak < vcfg.absolute_floor * 4);
                push_job(spec);
            } else if (spec && sil == 0) {
                spec->stale = true; spec.reset(); ++n_stale;   // speech resumed
            }
        }
        was_speaking = vad.speaking();

        for (auto & e : ev) {
            auto u = std::make_shared<Utt>();
            u->uid = uid++;
            if (live) { u->src = open_src; u->tgt = open_tgt; }
            else { const Seg & s = seg_at((size_t)(e.t_start_ms * 16)); u->src = s.src; u->tgt = s.tgt; u->item = (int)(&s - segs.data()); }
            u->audio_s = e.audio.size() / sizeof(float) / 16000.0;
            u->t_start = e.t_start_ms; u->t_last = e.t_last_ms; u->t_detect = e.t_detect_ms; u->n_stale = n_stale;
            if (silero.ok()) {   // share of the 32 ms windows from first to last speech that Silero calls speech
                const size_t a = (size_t)(e.t_start_ms / 32), b = std::min(speech_p.size(), (size_t)(e.t_last_ms / 32) + 1);
                int n = 0, yes = 0;
                for (size_t k = a; k < b; ++k) { ++n; yes += speech_p[k] > 0.5f; }
                u->speech = n ? (double)yes / n : 0.0;
                u->speech_s = yes * 0.032;
            }
            u->segs = cut_jobs;
            if (spec && !spec->stale) {
                u->job = spec; u->speculative = true;
            } else {
                u->job = std::make_shared<AsrJob>();
                u->job->uid = u->uid; u->job->src = auto_lang ? std::string() : u->src; u->job->cands = {u->src, u->tgt};
                const float * pcm = (const float *)e.audio.data();
                const size_t n = e.audio.size() / sizeof(float);
                if (committed < n) u->job->audio.assign(pcm + committed, pcm + n);
                else u->job->empty = true;
                push_job(u->job);
            }
            spec.reset(); n_stale = 0; cut_jobs.clear(); frame_rms.clear(); committed = 0;
            mt_q.push(u);
        }
    }
    asr_q.close(); mt_q.close();
    asr_th.join(); mt_th.join(); tts_th.join();

    // report
    std::ofstream jo(out_jsonl);
    std::vector<double> m1;
    std::sort(done.begin(), done.end(), [](auto & a, auto & b) { return a->uid < b->uid; });
    for (auto & u : done) {
        auto rel = [&](double t) { return t < 0 ? -1.0 : t - u->t_last; };
        jo << "{\"uid\":" << u->uid << (u->item >= 0 ? ",\"item\":" + std::to_string(u->item) : std::string()) << ",\"src\":\"" << u->src << "\",\"tgt\":\"" << u->tgt << "\""
           << (auto_lang ? ",\"lid\":\"" + u->lid + "\",\"lid_margin\":" + std::to_string(u->lid_margin) : std::string())
           << (u->lid_asr.empty() ? std::string() : ",\"lid_asr\":\"" + u->lid_asr + "\"")
           << ",\"audio_s\":" << u->audio_s << ",\"vad_ms\":" << (u->t_detect - u->t_last)
           << ",\"speculative\":" << (u->speculative ? 1 : 0) << ",\"n_stale\":" << u->n_stale
           << ",\"n_segs\":" << (u->segs.size() + 1)
           << ",\"asr_nan\":" << (int)std::count_if(u->segs.begin(), u->segs.end(), [](auto & j) { return j->nan; }) + (u->job->nan ? 1 : 0)
           << ",\"asr_fallback\":" << (u->job->fallback || std::any_of(u->segs.begin(), u->segs.end(), [](auto & j) { return j->fallback; }) ? 1 : 0)
           << ",\"asr_done_ms\":" << rel(u->asr_done)
           << ",\"speech\":" << u->speech << ",\"speech_s\":" << u->speech_s << ",\"skip\":\"" << u->skip << "\"" << (u->too_fast ? ",\"too_fast\":true" : "")
           << ",\"asr_tail\":{\"audio_s\":" << u->job->audio.size() / 16000.0 << ",\"enc\":" << u->job->timing.enc
           << ",\"prefill\":" << u->job->timing.prefill << ",\"pick\":" << u->job->timing.pick << ",\"decode\":" << u->job->timing.decode
           << ",\"n_audio\":" << u->job->timing.n_audio << ",\"n_text\":" << u->job->timing.n_text
           << ",\"start_after_last\":" << (u->job->t_start < 0 ? -1.0 : u->job->t_start - u->t_last) << "}"
           << ",\"mt_how\":\"" << u->mt_how << "\",\"mt_swap_ms\":" << u->mt_swap_ms
           << ",\"mt1_ms\":" << rel(u->t_mt_first) << ",\"clause1_ms\":" << rel(u->t_clause1)
           << ",\"voice1_ms\":" << rel(u->t_voice1) << ",\"mt_cut\":" << (u->mt_cut ? 1 : 0)
           << ",\"asr_text\":\"" << json_escape(u->text) << "\",\"mt_text\":\"" << json_escape(u->mt_text) << "\"}\n";
        if (u->t_mt_first >= 0) m1.push_back(rel(u->t_mt_first));
        std::printf("[%2d] %s->%s %4.1fs  segs %zu%s  asr_done %5.0f  swap %-7s %4.0f  mt1 %5.0f  voice1 %5.0f  | %.50s\n",
                    u->uid, u->src.c_str(), u->tgt.c_str(), u->audio_s, u->segs.size() + 1,
                    (u->job->fallback || std::any_of(u->segs.begin(), u->segs.end(), [](auto & j) { return j->fallback; })) ? " FALLBACK" : "",
                    rel(u->asr_done), u->mt_how.c_str(), u->mt_swap_ms, rel(u->t_mt_first),
                    rel(u->t_voice1), u->text.c_str());
    }
    if (!m1.empty()) {
        std::sort(m1.begin(), m1.end());
        std::printf("last speech -> first MT token: median %.0f  p90 %.0f  max %.0f  (>2s: %d/%zu)\n",
                    m1[m1.size() / 2], m1[m1.size() * 9 / 10], m1.back(),
                    (int)std::count_if(m1.begin(), m1.end(), [](double x) { return x > 2000; }), m1.size());
    }
    {
        std::vector<double> v1;
        for (auto & u : done) if (u->t_voice1 >= 0) v1.push_back(u->t_voice1 - u->t_last);
        std::sort(v1.begin(), v1.end());
        if (!v1.empty())
            std::printf("last speech -> first voice:    median %.0f  p90 %.0f  max %.0f\n",
                        v1[v1.size() / 2], v1[v1.size() * 9 / 10], v1.back());
        std::printf("ASR NaN guard: %d non-finite decodes, %d re-run on GPU | peak temp NSP %.1f C, CPU %.1f C%s\n",
                    n_nan.load(), n_fallback.load(), peak_nsp, peak_cpu, thermal_stop ? " | STOPPED: over --max-temp" : "");
    }
    if (live) std::printf("live: mic xruns %d%s\n", mic.xruns(), rec_wav.empty() ? "" : (", mic recorded to " + rec_wav).c_str());
    // output speech on the same clock
    if (!live || out_wav_set) {
        std::ofstream f(out_wav, std::ios::binary);
        auto w32 = [&](uint32_t v) { f.write((char *)&v, 4); };
        auto w16 = [&](uint16_t v) { f.write((char *)&v, 2); };
        uint32_t db = out_audio.size() * 2;
        f.write("RIFF", 4); w32(36 + db); f.write("WAVE", 4); f.write("fmt ", 4); w32(16); w16(1); w16(1);
        w32(22050); w32(44100); w16(2); w16(16); f.write("data", 4); w32(db);
        for (float s : out_audio) { int16_t v = (int16_t)(std::max(-1.f, std::min(1.f, s)) * 32767); f.write((char *)&v, 2); }
    }
    for (auto & v : tts) std::printf("MT prompt state %s: %zu KB\n", v.first.c_str(), mt.saved_bytes(v.first) / 1024);
    llama_backend_free();
    return 0;
}
