// Gamepad: presses are edges, the replayed initial state is not a press, the d-pad hat becomes
// four buttons, and an unplugged device is reopened. A FIFO stands in for /dev/input/js0 (it
// cannot answer the joystick ioctls, so the hid-playstation layout is assumed).
//
// With an argument, reads that device for N seconds and prints every press (a manual check):
//   test_gamepad /dev/input/js0 10
#include "Gamepad.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <linux/joystick.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
int failures = 0;
void check(bool ok, const char * what)
{
  if(!ok)
  {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

void send(int fd, int type, int number, int value)
{
  js_event e{};
  e.type = static_cast<__u8>(type);
  e.number = static_cast<__u8>(number);
  e.value = static_cast<__s16>(value);
  if(write(fd, &e, sizeof(e)) != sizeof(e))
  {
    std::perror("write");
    std::exit(2);
  }
}

using B = Gamepad::Button;
} // namespace

int main(int argc, char ** argv)
{
  if(argc > 1)
  {
    Gamepad pad;
    pad.device(argv[1]);
    const double seconds = argc > 2 ? std::atof(argv[2]) : 10.0;
    const auto t0 = std::chrono::steady_clock::now();
    bool announced = false;
    while(true)
    {
      const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if(t > seconds) { break; }
      for(B b : pad.poll(t))
      {
        std::printf("%.2f s  %s%s\n", t, Gamepad::name(b), pad.held(B::L1) && b != B::L1 ? "  (L1 held)" : "");
        std::fflush(stdout);
      }
      if(pad.connected() && !announced)
      {
        std::printf("connected: %s\n", pad.name().c_str());
        std::fflush(stdout);
        announced = true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if(!announced) { std::printf("never connected to %s\n", argv[1]); return 1; }
    return 0;
  }

  char dir[] = "/tmp/test_gamepad_XXXXXX";
  if(!mkdtemp(dir)) { std::perror("mkdtemp"); return 2; }
  const std::string fifo = std::string(dir) + "/js";
  if(mkfifo(fifo.c_str(), 0600) != 0) { std::perror("mkfifo"); return 2; }

  Gamepad pad;
  pad.device(fifo);
  pad.retryPeriod = 1.0;

  // The writer first (O_RDWR never blocks on a FIFO), so the reader never sees end-of-file.
  int w = open(fifo.c_str(), O_RDWR | O_NONBLOCK);
  check(pad.poll(0.0).empty(), "nothing pending at open");
  check(pad.connected(), "opens a FIFO");

  // The kernel replays the current state on open: L1 already held is held, not pressed.
  send(w, JS_EVENT_BUTTON | JS_EVENT_INIT, 4, 1);
  send(w, JS_EVENT_AXIS | JS_EVENT_INIT, 7, 0);
  check(pad.poll(0.1).empty(), "the initial state is not a press");
  check(pad.held(B::L1), "the initial state sets what is held");

  send(w, JS_EVENT_BUTTON, 0, 1); // Cross down
  auto p = pad.poll(0.2);
  check(p.size() == 1 && p[0] == B::Cross, "Cross pressed");
  send(w, JS_EVENT_BUTTON, 0, 1); // repeated down: not a new press
  check(pad.poll(0.3).empty(), "a held button presses once");
  send(w, JS_EVENT_BUTTON, 0, 0);
  check(pad.poll(0.4).empty() && !pad.held(B::Cross), "release is not a press");

  send(w, JS_EVENT_BUTTON, 1, 1); // Circle
  send(w, JS_EVENT_BUTTON, 3, 1); // Square
  send(w, JS_EVENT_BUTTON, 2, 1); // Triangle
  p = pad.poll(0.5);
  check(p.size() == 3 && p[0] == B::Circle && p[1] == B::Square && p[2] == B::Triangle,
        "several presses in one poll, in order (hid-playstation layout)");

  send(w, JS_EVENT_AXIS, 7, -32767); // d-pad up
  p = pad.poll(0.6);
  check(p.size() == 1 && p[0] == B::Up && pad.held(B::Up), "hat y negative is Up");
  send(w, JS_EVENT_AXIS, 7, 32767); // straight to down
  p = pad.poll(0.7);
  check(p.size() == 1 && p[0] == B::Down && !pad.held(B::Up), "hat y positive is Down, Up released");
  send(w, JS_EVENT_AXIS, 6, -32767);
  send(w, JS_EVENT_AXIS, 6, 32767);
  p = pad.poll(0.8);
  check(p.size() == 2 && p[0] == B::Left && p[1] == B::Right, "hat x is Left/Right");
  send(w, JS_EVENT_AXIS, 0, -32767); // a stick: ignored
  check(pad.poll(0.9).empty(), "the sticks are ignored");
  send(w, JS_EVENT_BUTTON, 8, 1);
  send(w, JS_EVENT_BUTTON, 9, 1);
  p = pad.poll(1.0);
  check(p.size() == 2 && p[0] == B::Share && p[1] == B::Options, "Share and Options");

  // Unplugged: the writer goes away, the reader sees end-of-file and lets go of everything.
  close(w);
  check(pad.poll(1.1).empty(), "nothing from a closed device");
  check(!pad.connected() && !pad.held(B::L1), "disconnected, nothing held");
  check(pad.poll(1.5).empty() && !pad.connected(), "waits retryPeriod before reopening");
  w = open(fifo.c_str(), O_RDWR | O_NONBLOCK);
  pad.poll(2.2);
  check(pad.connected(), "reopened after retryPeriod");
  send(w, JS_EVENT_BUTTON, 0, 1);
  p = pad.poll(2.3);
  check(p.size() == 1 && p[0] == B::Cross, "presses again after reconnecting");

  close(w);
  pad.close();
  unlink(fifo.c_str());
  rmdir(dir);

  // A device that does not exist: no crash, nothing pressed.
  Gamepad none;
  none.device("/nonexistent/js9");
  check(none.poll(0.0).empty() && !none.connected(), "a missing device is just not connected");

  if(failures == 0) { std::printf("test_gamepad: all passed\n"); }
  return failures == 0 ? 0 : 1;
}
