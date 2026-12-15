#pragma once

#include <array>
#include <string>
#include <vector>

/** A game pad read through the Linux joystick interface (/dev/input/jsN), polled from the
 * controller's loop without ever blocking it.
 *
 * Made for the DualShock 4 the operator holds during collection: the controller maps its
 * buttons to the Episode tab's actions (see CollabPegInHoleController::updateGamepad). This class
 * only reads: it reports the buttons that went down since the last poll and which are held.
 *
 * The buttons are named by what the kernel says they are (BTN_SOUTH, ABS_HAT0X, ...), read with
 * JSIOCGBTNMAP / JSIOCGAXMAP, so the hid-playstation and older hid-sony layouts both work; when
 * the device cannot say (a FIFO in the unit test), the hid-playstation order is assumed.
 * Unplugging is survived: the device is reopened every `retryPeriod` seconds until it is back.
 * The state the kernel replays on open (JS_EVENT_INIT) sets what is held and is never a press. */
class Gamepad
{
public:
  enum class Button
  {
    Cross,
    Circle,
    Square,
    Triangle,
    L1,
    R1,
    L2,
    R2,
    Share,
    Options,
    PS,
    L3,
    R3,
    Up,
    Down,
    Left,
    Right,
    Count
  };
  static constexpr int NButtons = static_cast<int>(Button::Count);

  ~Gamepad();

  /** Where to read it (default /dev/input/js0). Closes the current device. */
  void device(const std::string & path);
  const std::string & device() const { return path_; }

  /** Read everything pending; returns the buttons that went down, in order. `now` [s] paces the
   * reconnection attempts. Returns nothing while disconnected. */
  std::vector<Button> poll(double now);

  bool held(Button b) const { return held_[static_cast<std::size_t>(b)]; }
  bool connected() const { return fd_ >= 0; }
  /** The name the device reports, or "" when it is not connected. */
  const std::string & name() const { return name_; }
  void close();

  static const char * name(Button b);

  double retryPeriod = 2.0; // s

private:
  void open();
  void setButton(int index, bool down, bool init, std::vector<Button> & pressed);
  void setAxis(int index, int value, bool init, std::vector<Button> & pressed);
  void set(Button b, bool down, bool init, std::vector<Button> & pressed);

  std::string path_ = "/dev/input/js0";
  std::string name_;
  int fd_ = -1;
  double nextTry_ = 0.0;
  std::vector<int> buttonMap_; // joystick button index -> Button, -1 if unused
  std::vector<int> axisMap_; // joystick axis index -> 0 hat x, 1 hat y, -1 if unused
  std::array<bool, NButtons> held_{};
};
