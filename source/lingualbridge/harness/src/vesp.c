// vesp: a virtual ESP32 button box for the translator supervisor.
//
// The supervisor (translator_boot.sh) and the translator (s2st_mono --esp) talk to the button box over a
// serial port, one byte per message (see mono.cc's header). vesp creates a pseudo-terminal and links its
// slave side to LINK (e.g. /data/local/tmp/s2st-qdc/esp.tty), which they open instead of /dev/ttyACM0.
// Into that port it feeds:
//   - bytes written to the FIFO IN (e.g. `printf 2 > esp.in` from adb shell: "press button 2");
//   - everything the real box sends, when one is plugged in (REAL glob, default /dev/ttyACM*), so the box
//     and adb can be used together and the box can be unplugged and replugged at any time.
// Everything the translator sends back goes to the real box (its LEDs) and to the LOG and STATE files.
//
//   vesp LINK IN STATE LOG [REAL_DIR_PREFIX]
//
// Commands (IN): '1'..'9' mode N, '0' rest, '+' / '-' volume, 'W' watchdog. Other bytes are ignored.
// STATE holds one line: what the box's LEDs would show (mode N live / loading N / rest / hot / error).
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static const char *g_log_path, *g_state_path;
static int g_real = -1;
static char g_real_name[64];

static void logf_(const char *fmt, ...) {
    FILE *f = fopen(g_log_path, "a");
    if (!f) return;
    time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm);
    char ts[32]; strftime(ts, sizeof ts, "%F %T", &tm);
    fprintf(f, "%s ", ts);
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f); fclose(f);
}

static void set_state(const char *s) {
    char tmp[512]; snprintf(tmp, sizeof tmp, "%s.tmp", g_state_path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "%s\n", s); fclose(f); rename(tmp, g_state_path);
}

static void make_raw(int fd) {
    struct termios t;
    if (tcgetattr(fd, &t) == 0) { cfmakeraw(&t); t.c_cc[VMIN] = 1; t.c_cc[VTIME] = 0; tcsetattr(fd, TCSANOW, &t); }
}

static void real_try_open(void) {   // first /dev/ttyACM* that opens
    DIR *d = opendir("/dev");
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (strncmp(e->d_name, "ttyACM", 6) != 0) continue;
        char p[300]; snprintf(p, sizeof p, "/dev/%s", e->d_name);
        int fd = open(p, O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (fd < 0) continue;
        make_raw(fd);
        g_real = fd; snprintf(g_real_name, sizeof g_real_name, "%s", p);
        logf_("button box plugged in: %s (relayed)", p);
        break;
    }
    closedir(d);
}

static void real_close(const char *why) {
    logf_("button box gone (%s): %s", why, g_real_name);
    close(g_real); g_real = -1;
}

static int is_cmd(char c) { return (c >= '0' && c <= '9') || c == '+' || c == '-' || c == 'W'; }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: vesp LINK IN STATE LOG\n"); return 2; }
    const char *link_path = argv[1], *in_path = argv[2];
    g_state_path = argv[3]; g_log_path = argv[4];
    signal(SIGPIPE, SIG_IGN);

    int m = posix_openpt(O_RDWR | O_NOCTTY);
    if (m < 0 || grantpt(m) || unlockpt(m)) { perror("pty"); return 1; }
    const char *slave = ptsname(m);
    // Hold a slave fd ourselves: while no other process has the slave open, reads on the master fail with
    // EIO and the kernel drops queued input when the last slave fd closes (see translator_boot.sh).
    int s = open(slave, O_RDWR | O_NOCTTY);
    if (s < 0) { perror(slave); return 1; }
    make_raw(s);
    unlink(link_path);
    if (symlink(slave, link_path)) { perror(link_path); return 1; }
    chmod(slave, 0660);

    unlink(in_path);
    if (mkfifo(in_path, 0620)) { perror(in_path); return 1; }
    int in = open(in_path, O_RDWR | O_NONBLOCK);   // O_RDWR: never sees EOF when a writer goes away
    if (in < 0) { perror(in_path); return 1; }

    logf_("virtual box up: %s -> %s, commands: %s", link_path, slave, in_path);
    set_state("rest (no translator answer yet)");
    int pending = 0;          // mode pressed, not yet answered (the box would blink)
    time_t last_scan = 0;

    for (;;) {
        if (g_real < 0 && time(NULL) != last_scan) { last_scan = time(NULL); real_try_open(); }
        struct pollfd p[3] = {{m, POLLIN, 0}, {in, POLLIN, 0}, {g_real, POLLIN, 0}};
        int n = poll(p, g_real >= 0 ? 3 : 2, 1000);
        if (n < 0) { if (errno == EINTR) continue; perror("poll"); return 1; }
        char buf[64];
        if (p[1].revents & POLLIN) {          // adb "button presses"
            ssize_t k = read(in, buf, sizeof buf);
            for (ssize_t i = 0; i < k; i++) {
                if (!is_cmd(buf[i])) continue;
                if (write(m, &buf[i], 1) != 1) logf_("write to pty failed: %s", strerror(errno));
                logf_("adb press: %c", buf[i]);
                if (buf[i] >= '1' && buf[i] <= '9') {
                    pending = buf[i] - '0';
                    char st[64]; snprintf(st, sizeof st, "loading %d (blinking)", pending); set_state(st);
                }
            }
        }
        if (g_real >= 0 && (p[2].revents & (POLLIN | POLLHUP | POLLERR))) {   // real box -> translator
            ssize_t k = read(g_real, buf, sizeof buf);
            if (k <= 0 && !(k < 0 && errno == EAGAIN)) real_close(k == 0 ? "EOF" : strerror(errno));
            for (ssize_t i = 0; i < k; i++) {
                if (write(m, &buf[i], 1) != 1) logf_("write to pty failed: %s", strerror(errno));
                if (buf[i] != 'W') logf_("box press: %c", buf[i]);
                if (buf[i] >= '1' && buf[i] <= '9') {
                    pending = buf[i] - '0';
                    char st[64]; snprintf(st, sizeof st, "loading %d (blinking)", pending); set_state(st);
                }
            }
        }
        if (p[0].revents & POLLIN) {          // translator / supervisor -> box
            ssize_t k = read(m, buf, sizeof buf);
            for (ssize_t i = 0; i < k; i++) {
                char c = buf[i];
                if (g_real >= 0 && write(g_real, &c, 1) != 1) real_close("write failed");
                if (c == 'W') continue;
                char st[64];
                if (c >= '1' && c <= '9') { snprintf(st, sizeof st, "mode %c live", c); pending = 0; }
                else if (c == '0') { snprintf(st, sizeof st, "rest"); pending = 0; }
                else if (c == 'H') snprintf(st, sizeof st, "hot / waiting (all slow blink)");
                else if (c == 'E') snprintf(st, sizeof st, "error (one by one); press a mode to retry");
                else continue;
                set_state(st); logf_("translator: %c = %s", c, st);
            }
        }
    }
}
