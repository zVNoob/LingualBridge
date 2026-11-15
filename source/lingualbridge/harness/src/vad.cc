#include "vad.h"

#include <cmath>

namespace s2st {

// Package the open utterance as an event and return to silence.
VadEvent Vad::close(double t_detect_ms) {
    VadEvent e;
    e.index       = idx_++;
    e.t_start_ms  = t_start_;
    e.t_last_ms   = t_last_;
    e.t_detect_ms = t_detect_ms;
    e.audio.assign((const char *)buf_.data(), buf_.size() * sizeof(float));
    buf_.clear();
    speaking_ = false;
    lead_ = 0;
    return e;
}

std::vector<VadEvent> Vad::feed(const std::vector<float> & samples, double t0_ms) {
    std::vector<VadEvent> out;
    const int sps = 16000;
    const int frame = cfg_.frame_ms * sps / 1000;
    const size_t pre_max = (size_t)cfg_.preroll_ms * sps / 1000;
    const size_t win = (size_t)(cfg_.floor_window_ms / cfg_.frame_ms);
    const long calib = cfg_.calibrate_ms / cfg_.frame_ms;
    const size_t max_utt = (size_t)cfg_.max_utterance_ms * sps / 1000;

    size_t off = 0;
    while (off < samples.size()) {
        size_t n = std::min((size_t)frame, samples.size() - off);
        double f_end   = t0_ms + 1000.0 * (off + n) / sps;

        double acc = 0;
        for (size_t i = 0; i < n; ++i) acc += (double)samples[off + i] * samples[off + i];
        double rms = std::sqrt(acc / (double)n);
        ++n_frames_;

        // Floor guard: never below the quietest frame of the last window, so a floor
        // that started (or drifted) under the room's noise recovers -- inside an
        // utterance only once it has been open stuck_ms (see vad.h).
        if (win > 0) {
            levels_.push_back(rms);
            if (levels_.size() > win) levels_.pop_front();
            const bool may = !speaking_ || buf_.size() > lead_ + (size_t)cfg_.stuck_ms * sps / 1000;
            if (levels_.size() == win && may) {
                const double mn = *std::min_element(levels_.begin(), levels_.end());
                if (mn > floor_) floor_ = mn;
            }
        }

        if (n_frames_ <= calib) {
            // calibration: learn the floor fast, never open
            floor_ = n_frames_ == 1 ? std::max(rms, 1e-5) : std::max(0.8 * floor_ + 0.2 * rms, 1e-5);
            pre_.insert(pre_.end(), samples.begin() + off, samples.begin() + off + n);
            while (pre_.size() > pre_max) pre_.pop_front();
            off += n;
            continue;
        }

        const bool loud = rms > std::max(floor_ * cfg_.onset_ratio, cfg_.absolute_floor);
        const bool quiet = rms < floor_ * cfg_.offset_ratio;
        // Starting an utterance also needs onset_floor; continuing one does not, so soft
        // endings and pauses inside a sentence still count as speech (no extra splits).
        const bool active = speaking_ ? loud
                                      : loud && rms > cfg_.onset_floor;

        if (active) {
            ++run_on_;
            run_off_ = 0;
            if (!speaking_ && run_on_ >= cfg_.onset_frames) {
                speaking_ = true;
                // back-date the start to when the run actually began
                t_start_ = f_end - (double)(run_on_ - 1) * cfg_.frame_ms;
                // start the buffer with the pre-roll: it holds the onset frames that
                // were still being counted, and any soft start below the threshold
                buf_.assign(pre_.begin(), pre_.end());
                lead_ = buf_.size();
                pre_.clear();
            }
        } else {
            run_on_ = 0;
            if (!speaking_ && !loud) {
                // track the noise floor only while silent (a frame that is loud but below
                // onset_floor is not silence: counting it raised the floor and split sentences)
                floor_ = (1.0 - cfg_.noise_floor_alpha) * floor_ + cfg_.noise_floor_alpha * rms;
                if (floor_ < 1e-5) floor_ = 1e-5;
            }
        }

        // Buffer EVERY frame while the utterance is open, not just the loud
        // ones. Pauses inside a sentence carry meaning ("yes ... the motor is
        // broken"), so dropping low-energy frames splices the utterance
        // together and shifts it out of alignment with the source timeline.
        // The trailing hangover is removed once, on close.
        if (speaking_) {
            buf_.insert(buf_.end(), samples.begin() + off, samples.begin() + off + n);
            if (loud) t_last_ = f_end;
        } else {
            pre_.insert(pre_.end(), samples.begin() + off, samples.begin() + off + n);
            while (pre_.size() > pre_max) pre_.pop_front();
        }

        if (speaking_ && !loud) {
            ++run_off_;
            if (quiet && run_off_ * cfg_.frame_ms >= cfg_.hangover_ms) {
                size_t hang = (size_t)(cfg_.hangover_ms * sps / 1000);
                if (buf_.size() > hang) buf_.resize(buf_.size() - hang);
                if (buf_.size() > lead_ + (size_t)(cfg_.min_utterance_ms * sps / 1000)) out.push_back(close(f_end));
                else { buf_.clear(); speaking_ = false; lead_ = 0; }
            }
        }
        if (speaking_ && max_utt > 0 && buf_.size() >= max_utt)
            out.push_back(close(f_end));   // runaway guard; a continuing voice reopens at once
        off += n;
    }
    return out;
}

std::vector<VadEvent> Vad::flush(double t_end_ms) {
    std::vector<VadEvent> out;
    if (!speaking_ || buf_.empty()) return out;
    const int sps = 16000;
    size_t keep = buf_.size() > (size_t)(cfg_.hangover_ms * sps / 1000)
                      ? buf_.size() - (size_t)(cfg_.hangover_ms * sps / 1000)
                      : 0;
    if (keep > lead_ + (size_t)(cfg_.min_utterance_ms * sps / 1000)) {
        buf_.resize(keep);
        out.push_back(close(t_end_ms));
    }
    buf_.clear();
    speaking_ = false;
    lead_ = 0;
    return out;
}

} // namespace s2st
