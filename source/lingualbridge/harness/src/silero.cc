#include "silero.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdio>
#include <cstring>

namespace s2st {

namespace {
constexpr int CONTEXT = 64;               // v5 at 16 kHz: previous window's tail, prepended
constexpr int STATE = 2 * 1 * 128;        // [2, batch 1, 128]
}

struct SileroVad::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "silero"};
    Ort::SessionOptions so;
    std::unique_ptr<Ort::Session> sess;
    Ort::MemoryInfo mem{Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)};
    std::array<float, CONTEXT + WINDOW> input{};   // context + window
    std::array<float, STATE> state{};
    int64_t sr = 16000;
    std::vector<float> pending;                    // samples not yet a full window
};

SileroVad::SileroVad() = default;
SileroVad::~SileroVad() = default;

bool SileroVad::load(const std::string & onnx_path) {
    auto p = std::make_unique<Impl>();
    try {
        p->so.SetIntraOpNumThreads(1);             // tiny model: one thread, no contention with TTS
        p->so.SetInterOpNumThreads(1);
        p->sess = std::make_unique<Ort::Session>(p->env, onnx_path.c_str(), p->so);
    } catch (const Ort::Exception & e) {
        std::fprintf(stderr, "silero: cannot load %s: %s\n", onnx_path.c_str(), e.what());
        return false;
    }
    impl_ = std::move(p);
    return true;
}

void SileroVad::reset() {
    if (!impl_) return;
    impl_->input.fill(0.f); impl_->state.fill(0.f); impl_->pending.clear();
}

void SileroVad::feed(const float * x, size_t n, std::vector<float> * probs) {
    if (!impl_) return;
    Impl & s = *impl_;
    s.pending.insert(s.pending.end(), x, x + n);
    size_t off = 0;
    static const char * in_names[] = {"input", "state", "sr"};
    static const char * out_names[] = {"output", "stateN"};
    const std::array<int64_t, 2> in_shape{1, CONTEXT + WINDOW};
    const std::array<int64_t, 3> st_shape{2, 1, 128};
    while (s.pending.size() - off >= (size_t)WINDOW) {
        std::memcpy(s.input.data() + CONTEXT, s.pending.data() + off, WINDOW * sizeof(float));
        off += WINDOW;
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<float>(s.mem, s.input.data(), s.input.size(), in_shape.data(), in_shape.size()));
        in.push_back(Ort::Value::CreateTensor<float>(s.mem, s.state.data(), s.state.size(), st_shape.data(), st_shape.size()));
        in.push_back(Ort::Value::CreateTensor<int64_t>(s.mem, &s.sr, 1, nullptr, 0));   // scalar
        float p = 0.f;
        try {
            auto out = s.sess->Run(Ort::RunOptions{nullptr}, in_names, in.data(), in.size(), out_names, 2);
            p = out[0].GetTensorData<float>()[0];
            std::memcpy(s.state.data(), out[1].GetTensorData<float>(), STATE * sizeof(float));
        } catch (const Ort::Exception & e) {
            std::fprintf(stderr, "silero: %s\n", e.what());
        }
        // the next window's context is the tail of this one
        std::memmove(s.input.data(), s.input.data() + WINDOW, CONTEXT * sizeof(float));
        probs->push_back(p);
    }
    s.pending.erase(s.pending.begin(), s.pending.begin() + off);
}

}  // namespace s2st
