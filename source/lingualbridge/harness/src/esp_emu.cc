// esp_emu.cc -- stand-in for the ESP32 mode switch, for testing translator_boot.sh / s2st_mono --esp
// on the phone without the real device. Creates a pseudo-terminal, links its slave end to LINK
// (default /data/local/tmp/esp_tty; point ESP_DEV or --esp there), then:
//   - every byte read from stdin is sent to the translator side (type 0..3, W, + or -; newlines ignored)
//   - every byte the translator side sends back is printed with a timestamp:  "<- 2  12.345 s"
// Scripted use:  (sleep 1; printf 2; sleep 40; printf 0) | esp_emu
// The slave end is held open here too, so the other side may open and close it freely.
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <termios.h>
#include <unistd.h>

int main(int argc, char ** argv) {
    const std::string link = argc > 1 ? argv[1] : "/data/local/tmp/esp_tty";
    const int m = posix_openpt(O_RDWR | O_NOCTTY);
    if (m < 0 || grantpt(m) || unlockpt(m)) { std::perror("ptmx"); return 1; }
    const char * slave = ptsname(m);
    const int s = open(slave, O_RDWR | O_NOCTTY);     // kept open: no hangup between the other side's opens
    termios t{};
    tcgetattr(s, &t); cfmakeraw(&t); tcsetattr(s, TCSANOW, &t);
    unlink(link.c_str());
    if (symlink(slave, link.c_str())) { std::perror("symlink"); return 1; }
    std::printf("esp_emu: %s -> %s\n", link.c_str(), slave); std::fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    bool in_open = true;
    for (;;) {
        pollfd p[2] = {{m, POLLIN, 0}, {0, POLLIN, 0}};
        if (poll(p, in_open ? 2 : 1, -1) < 0 && errno != EINTR) break;
        char c;
        if (p[0].revents & POLLIN) {
            if (read(m, &c, 1) == 1) { std::printf("<- %c  %.3f s\n", c, secs()); std::fflush(stdout); }
        }
        if (in_open && (p[1].revents & (POLLIN | POLLHUP))) {
            if (read(0, &c, 1) != 1) { in_open = false; continue; }   // stdin done: keep listening
            if (c == '\n' || c == '\r') continue;
            if (write(m, &c, 1) == 1) { std::printf("-> %c  %.3f s\n", c, secs()); std::fflush(stdout); }
        }
    }
    unlink(link.c_str());
    return 0;
}
