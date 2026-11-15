// silero.h -- Silero VAD v5 (snakers4/silero-vad, MIT; ONNX via onnxruntime, CPU) as a speech
// detector next to the energy VAD (vad.h). The energy VAD still cuts utterances (fast, tuned);
// Silero says whether there was speech in them at all. Without it, ASR turned room noise into
// whole stock sentences that MT then spoke (2026-11-09).
//
// Model: silero_vad.onnx v5.1.2, sha256 2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f.
// 16 kHz, windows of 512 samples (32 ms) with the previous window's last 64 samples as context,
// recurrent state carried across windows. Under 1 ms per window on the CPU.
#pragma once
#include <memory>
#include <string>
#include <vector>

namespace s2st {

class SileroVad {
public:
    static constexpr int WINDOW = 512;   // samples per decision at 16 kHz
    SileroVad();
    ~SileroVad();
    bool load(const std::string & onnx_path);
    bool ok() const { return impl_ != nullptr; }
    // Feed 16 kHz mono samples; appends one speech probability (0..1) per completed window.
    void feed(const float * x, size_t n, std::vector<float> * probs);
    void reset();                         // fresh state (e.g. a new file)
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace s2st
